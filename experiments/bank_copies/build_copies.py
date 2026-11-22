"""J1 — build the corrupted concept-copy banks (keyed, all seeds in one pass).

For each of the ≤K unique source images behind the frozen bank's medoid crops:
decode ONCE, then for every (seed, family) corrupt the full image, re-cut only
the needed bboxes, and CLIP-embed. Raw `encode_image` outputs (no L2 norm, fp16)
match C0's medoid space exactly. Resumable across chained short SLURM segments
via a per-stem progress sidecar.

Output (per seed, per family):
    copies/seed<s>/<family>_sev<S>.pt   {"C": (K,D), "kept_idx", "family", "seed", ...}

Usage:
    python build_copies.py                     # all seeds × 10 families (one read/img)
    python build_copies.py --seed 0            # one seed (SLURM-array friendly)
    DCBM_BUILD_MAX_SECONDS=1500 python build_copies.py --seed 0   # checkpoint before wall
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import exp_common as C  # noqa: E402
from cbm.dcbm.bank import (  # noqa: E402
    load_sam2_bboxes, recut_from_rgb,
)

# resolve_subset_images lives in the sibling corrupted_concept_bank runner.
sys.path.insert(0, str(REPO_ROOT / "experiments" / "corrupted_concept_bank"))
from run import resolve_subset_images  # noqa: E402


def _embed_blob_path(seed: int, family: str, severity: int) -> Path:
    return C.copies_dir(seed) / f"_embed_{family}_sev{severity}.pt"


def _atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None,
                    help="build only this seed's banks (SLURM-array friendly). "
                         "Default: all seeds in one image-read pass.")
    ap.add_argument("--severities", nargs="*", type=int, default=None,
                    help="build only these severities (default: config bank_severities). "
                         "Use to skip already-built sev (e.g. --severities 1 2 4 5).")
    ap.add_argument("--keys-only", action="store_true",
                    help="resolve + cache bank_keys.json (loads the 720MB clean "
                         "blob once), then exit. Run as a prep step so parallel "
                         "per-seed builds don't each reload the blob.")
    args = ap.parse_args()

    cfg = C.load_cfg()
    if args.keys_only:
        keys = C.resolve_bank_keys(cfg, force=True)
        needed = C.bank_keys_to_needed(keys)
        print(f"[keys] {len(keys)} centroids → {len(needed)} unique source images "
              f"→ {C.bank_keys_path()}")
        return 0

    dataset, model = cfg["dataset"], cfg["model"]
    seeds = [args.seed] if args.seed is not None else list(cfg["seeds"])
    if args.seed is not None and args.seed not in cfg["seeds"]:
        raise SystemExit(f"--seed {args.seed} not in config seeds {cfg['seeds']}")
    progress_tag = f"_seed{args.seed}" if args.seed is not None else ""
    families = list(cfg["families"])
    severities = (args.severities if args.severities
                  else [int(x) for x in cfg.get("bank_severities", [cfg["severity"]])])
    batch_size = int(cfg["batch_size"])
    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("GPU required for build_copies (CLIP forward)")
    max_seconds = float(os.environ.get("DCBM_BUILD_MAX_SECONDS", "0")) or None

    # --- what to build ---
    bank_keys = C.resolve_bank_keys(cfg)
    needed = C.bank_keys_to_needed(bank_keys)          # {stem: {crop_idx}}
    print(f"[build] {len(bank_keys)} bank centroids over {len(needed)} unique source images")

    all_imgs = resolve_subset_images(dataset)           # [(stem, cls, path)]
    img_by_stem = {stem: (cls, path) for stem, cls, path in all_imgs}
    missing = [s for s in needed if s not in img_by_stem]
    if missing:
        raise RuntimeError(f"{len(missing)} bank stems not in subset image list, e.g. {missing[:3]}")
    bboxes = load_sam2_bboxes(dataset)

    # --- resume state: per-(seed,family,sev) embed blob + shared per-stem progress ---
    blobs: dict[tuple[int, str, int], dict] = {}
    for s in seeds:
        for fam in families:
            for sev in severities:
                p = _embed_blob_path(s, fam, sev)
                blobs[(s, fam, sev)] = torch.load(p, weights_only=False) if p.exists() else {}
    progress_file = HERE / "copies" / f"_build_progress{progress_tag}.json"
    done: set[str] = set(json.load(open(progress_file))) if progress_file.exists() else set()
    if done:
        print(f"[resume] {len(done)} source images already processed")

    # --- CLIP ---
    import clip
    clip_model, preprocess = clip.load({"CLIP-ViT-B16": "ViT-B/16"}[model], device=device, jit=False)
    clip_model.eval()

    pending: list[tuple[tuple[int, str], str, str]] = []   # (blob_id, key, cls)
    pending_pil: list = []

    def flush():
        if not pending_pil:
            return
        batch = torch.stack([preprocess(im) for im in pending_pil]).to(device)
        with torch.no_grad():
            feats = clip_model.encode_image(batch).cpu()   # raw, fp16 — matches C0 space
        for (bid, key, cls), e in zip(pending, feats):
            blobs[bid][key] = [e, cls]
        pending.clear(); pending_pil.clear()

    def checkpoint():
        flush()
        for bid, blob in blobs.items():
            _atomic_save(blob, _embed_blob_path(*bid))
        _atomic_save_json(sorted(done), progress_file)

    t0 = time.time()
    stems = [s for s in needed if s not in done]
    hit_budget = False
    for n, stem in enumerate(stems):
        if max_seconds is not None and time.time() - t0 > max_seconds:
            hit_budget = True
            break
        cls, path = img_by_stem[stem]
        bb = bboxes.get(stem)
        idxs = sorted(needed[stem])
        if bb:
            bgr = cv2.imread(path)
            if bgr is None:
                raise FileNotFoundError(f"cv2.imread None for {path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            for s in seeds:
                for fam in families:
                    for sev in severities:
                        crops = recut_from_rgb(rgb, bb, dataset, fam, sev, stem, seed_salt=s)
                        for i in idxs:
                            crop = crops[i] if i < len(crops) else None
                            if crop is None:
                                continue
                            key = f"{stem}_OUT_CROP_{i}_X_.jpg"
                            pending.append(((s, fam, sev), key, cls))
                            pending_pil.append(crop)
                            if len(pending_pil) >= batch_size:
                                flush()
        done.add(stem)
        if (n + 1) % 200 == 0:
            checkpoint()
            print(f"[build] {len(done)}/{len(needed)} images ({time.time()-t0:.0f}s)")
    checkpoint()

    if hit_budget:
        print(f"[budget] hit max_seconds — {len(done)}/{len(needed)} images. Re-run to resume.")
        return 0

    # --- assemble keyed (K,D) copy banks, drop the progress sidecar ---
    C0 = C.frozen_artifacts(cfg, device="cpu")["centroids"].float()
    for s in seeds:
        for fam in families:
            for sev in severities:
                blob = blobs[(s, fam, sev)]
                C_copy, kept = C.assemble_copy_bank(blob, bank_keys, C0)
                _atomic_save(
                    {"C": C_copy, "kept_idx": kept, "family": fam, "seed": s,
                     "severity": sev, "n_kept": int(kept.numel()), "K": C_copy.shape[0]},
                    C.copy_bank_path(s, fam, sev),
                )
        print(f"[build] seed{s}: assembled {len(families)*len(severities)} copy banks "
              f"({len(families)} fam × {len(severities)} sev, K={C0.shape[0]})")
    if progress_file.exists():
        progress_file.unlink()
    print(f"[build] done in {time.time()-t0:.0f}s")
    return 0


def _atomic_save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


if __name__ == "__main__":
    raise SystemExit(main())

"""#1 — member-averaged per-family copy banks (handover doc §3.1 Approach A).

Instead of corrupting the single medoid crop behind each centroid (build_copies.py),
this corrupts ALL member crops of each clean cluster and averages — the doc's
prescribed, noise-robust construction. Crop-level corruption (doc §3.1 default):
resize image → 1024 (bbox space), cut the clean bbox crop, corrupt the CROP, embed.

Cluster membership is recovered by nearest-medoid assignment over the clean blob
(the original k-means labels were not saved); cached once. Members capped at
`--members` per cluster (deterministic first-N by key) to bound compute. Missing
clusters (0 members for a family) fall back to the clean centroid C0[j].

Output: copies_memavg/<family>_sev3.pt = {"C": (K,D), "n_members": (K,), ...}
Pilot one family first (cheap audit gate), then all:
    python build_memavg_copies.py --families gaussian_noise
    python build_memavg_copies.py                       # all 10
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import exp_common as C  # noqa: E402
from cbm.dcbm.bank import load_sam2_bboxes, _resize_for_bank  # noqa: E402
from recovery.pair_gen import apply_corruption_train  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "experiments" / "corrupted_concept_bank"))
from run import resolve_subset_images  # noqa: E402

MEMAVG_DIR = HERE / "copies_memavg"


def _atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def cluster_labels(cfg: dict, device: str) -> dict[str, int]:
    """{crop_key: cluster_id} by nearest-medoid (cosine) over the clean segcrop blob.
    Cached at copies_memavg/cluster_labels.pt (the 720MB blob is loaded once)."""
    p = MEMAVG_DIR / "cluster_labels.pt"
    if p.exists():
        return torch.load(p, weights_only=False)
    from cbm.dcbm.bank import stack_segcrop_emb
    C0 = C.frozen_artifacts(cfg, device="cpu")["centroids"].float()
    blob = torch.load(C.clean_segcrop_path(cfg["dataset"], cfg["model"]), weights_only=False)
    keys = list(blob)
    E = torch.from_numpy(stack_segcrop_emb(blob)).float()          # (N, D) raw
    En = torch.nn.functional.normalize(E, dim=1).to(device)
    Cn = torch.nn.functional.normalize(C0, dim=1).to(device)       # (K, D)
    labels = torch.empty(En.shape[0], dtype=torch.long)
    for s in range(0, En.shape[0], 20000):
        labels[s:s+20000] = (En[s:s+20000] @ Cn.t()).argmax(1).cpu()
    lab = {k: int(v) for k, v in zip(keys, labels.tolist())}
    _atomic_save(lab, p)
    print(f"[cluster] assigned {len(lab)} crops → {C0.shape[0]} clusters → {p.name}")
    return lab


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=None,
                    help="subset of families to build (default: all 10).")
    ap.add_argument("--members", type=int, default=32,
                    help="cap on member crops averaged per cluster.")
    args = ap.parse_args()

    cfg = C.load_cfg()
    dataset, model = cfg["dataset"], cfg["model"]
    severity = int(cfg["severity"])
    families = args.families or list(cfg["families"])
    batch_size = int(cfg["batch_size"])
    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("GPU required")
    fam_idx = {f: i for i, f in enumerate(cfg["families"])}

    C0 = C.frozen_artifacts(cfg, device="cpu")["centroids"].float()
    K, D = C0.shape
    labels = cluster_labels(cfg, device)

    # members per cluster (deterministic first-N by sorted key)
    by_cluster: dict[int, list[str]] = {}
    for k in sorted(labels):
        by_cluster.setdefault(labels[k], []).append(k)
    needed_keys = set()
    for j in range(K):
        for k in by_cluster.get(j, [])[: args.members]:
            needed_keys.add(k)
    # group needed crops by stem for one image read each
    per_stem: dict[str, list[tuple[int, int]]] = {}   # stem -> [(bbox_idx, cluster)]
    for k in needed_keys:
        stem, i = C.parse_crop_key(k)
        per_stem.setdefault(stem, []).append((i, labels[k]))
    print(f"[memavg] {len(needed_keys)} member crops over {len(per_stem)} images, "
          f"{len(families)} families, cap={args.members}")

    img_by_stem = {s: (c, p) for s, c, p in resolve_subset_images(dataset)}
    bboxes = load_sam2_bboxes(dataset)

    import clip
    clip_model, preprocess = clip.load({"CLIP-ViT-B16": "ViT-B/16"}[model], device=device, jit=False)
    clip_model.eval()

    # accumulator: per family, per cluster, list of member embeddings (fp16) —
    # kept so we can emit BOTH mean and medoid-of-corrupted (estimator-consistent
    # with the clean medoid bank). User Q 2026-08-20.
    members = {f: {} for f in families}   # family -> {cluster: [Tensor(D) fp16]}
    tag = "_".join(families) if args.families else "all"
    prog = MEMAVG_DIR / f"_memavg_progress_{tag}.json"
    acc = MEMAVG_DIR / f"_memavg_acc_{tag}.pt"
    done: set[str] = set()
    if prog.exists() and acc.exists():
        members = torch.load(acc, weights_only=False)["members"]
        done = set(json.load(open(prog)))
        print(f"[resume] {len(done)} images done")

    pend_pil, pend_fc = [], []   # PIL, (family, cluster)

    def flush():
        if not pend_pil:
            return
        batch = torch.stack([preprocess(im) for im in pend_pil]).to(device)
        with torch.no_grad():
            feats = clip_model.encode_image(batch).half().cpu()   # fp16 store
        for (f, cl), e in zip(pend_fc, feats):
            members[f].setdefault(cl, []).append(e)
        pend_pil.clear(); pend_fc.clear()

    def checkpoint():
        flush()
        _atomic_save({"members": members}, acc)
        json.dump(sorted(done), open(prog, "w"))

    max_seconds = float(os.environ.get("DCBM_BUILD_MAX_SECONDS", "0")) or None
    t0 = time.time(); n_new = 0; hit = False
    from PIL import Image
    stems = [s for s in per_stem if s not in done]
    for stem in stems:
        if max_seconds and time.time() - t0 > max_seconds:
            hit = True; break
        bb = bboxes.get(stem)
        if bb and stem in img_by_stem:
            _, path = img_by_stem[stem]
            bgr = cv2.imread(path)
            if bgr is None:
                raise FileNotFoundError(path)
            rgb = _resize_for_bank(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dataset)  # 1024 bbox space
            H, W = rgb.shape[:2]
            for (i, cl) in per_stem[stem]:
                if i >= len(bb):
                    continue
                x, y, w, h = bb[i]
                x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
                if x1 <= x0 or y1 <= y0:
                    continue
                crop = rgb[y0:y1, x0:x1]                        # CLEAN crop (crop-level)
                for f in families:
                    cseed = (i * 131 + fam_idx[f]) & 0xFFFFFFFF
                    cc = apply_corruption_train(dataset, crop, f, severity, seed=cseed)
                    cc = cc[..., ::-1]                          # imwrite channel-swap parity
                    pend_pil.append(Image.fromarray(np.ascontiguousarray(cc)))
                    pend_fc.append((f, cl))
                    if len(pend_pil) >= batch_size:
                        flush()
        done.add(stem); n_new += 1
        if n_new % 500 == 0:
            checkpoint(); print(f"[memavg] {len(done)}/{len(per_stem)} imgs ({time.time()-t0:.0f}s)")
    checkpoint()
    if hit:
        print(f"[budget] {len(done)}/{len(per_stem)} done — resume."); return 0

    # assemble BOTH mean and medoid banks (fallback C0 for empty clusters).
    from cbm.dcbm.bank import _medoid
    for f in families:
        Cmean = C0.clone(); Cmed = C0.clone(); cnt = torch.zeros(K, dtype=torch.long)
        for cl, lst in members[f].items():
            M = torch.stack(lst).float().numpy()          # (m, D)
            cnt[cl] = len(lst)
            Cmean[cl] = torch.from_numpy(M.mean(axis=0))
            Cmed[cl] = torch.from_numpy(_medoid(M))       # upstream median-medoid, like C0
        meta = {"n_members": cnt, "family": f, "severity": severity,
                "cap": args.members, "construction": "memavg_croplevel"}
        _atomic_save({"C": Cmean, **meta, "estimator": "mean"},
                     MEMAVG_DIR / f"{f}_sev{severity}.pt")
        _atomic_save({"C": Cmed, **meta, "estimator": "medoid"},
                     MEMAVG_DIR / f"{f}_sev{severity}_medoid.pt")
        print(f"[memavg] {f}: members/cluster={cnt.float().mean():.1f} "
              f"(empty {int((cnt==0).sum())}/{K}) → mean + medoid banks")
    for pth in (prog, acc):
        if pth.exists():
            pth.unlink()
    print(f"[memavg] done in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

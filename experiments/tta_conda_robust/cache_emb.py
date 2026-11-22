"""Stage 0 — full-test-split corrupted-CLIP-emb cache (seed-agnostic, CBM-agnostic).

Eval is the FULL 50k test split, so the corrupted CLIP embeddings are computed
once per corruption and shared across all CBMs, methods, and seeds. The per-seed
adaptation subset (N_adapt=1000) is sliced from these at adapt time.

    python cache_emb.py --corruption fog        # one corruption (array task)
    python cache_emb.py                          # all 10 corruptions

Layout:
    data/tta_conda_robust/test_clip_emb/imagenet/subset.pt        {ids, y, classes}  (full 50k)
    data/tta_conda_robust/test_clip_emb/imagenet/<corr>_sev3.pt   {clip_emb, ids}    (50k)

SLURM: stage imagenet_test.tar (+ imagenet_c_<corr>.tar for Hendrycks) into
$TMPDIR and export DCBM_IMAGENET_DIR / DCBM_IMGNET_C_DIR — see the emb sbatch.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import exp_common as common  # noqa: E402
from corruptions.corruption_eval import (  # noqa: E402
    _build_imagenet_corrupt_fn, _clip_forward_factory, _load_class_names, _load_clip,
)


def emb_root(dataset: str) -> Path:
    return REPO_ROOT / "data" / "tta_conda_robust" / "test_clip_emb" / dataset


def load_or_build_subset(dataset: str):
    """Full test split in canonical order: (ids, y, classes, cls_by_id)."""
    root = emb_root(dataset)
    root.mkdir(parents=True, exist_ok=True)
    sp = root / "subset.pt"
    if sp.exists():
        b = torch.load(sp, map_location="cpu")
        ids, y, classes = b["ids"], b["y"], b["classes"]
    else:
        ids, X, y, classes = common.clean_split(dataset, "test")
        torch.save({"ids": ids, "y": y, "classes": classes}, sp)
        print(f"[subset] full test N={len(ids)} → {sp}", flush=True)
    return ids, y, classes, _load_class_names(dataset, ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", default=None)
    args = ap.parse_args()
    cfg = common.load_cfg()
    dataset, sev = cfg["dataset"], int(cfg["severity"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids, y, classes, cls_by_id = load_or_build_subset(dataset)

    corruptions = [args.corruption] if args.corruption else list(cfg["corruptions"])
    root = emb_root(dataset)
    todo = [c for c in corruptions if not (root / f"{c}_sev{sev}.pt").exists()]
    if not todo:
        print("[emb] all requested corruptions cached"); return
    if device == "cpu":
        raise SystemExit("corrupted-emb caching requires GPU")

    clip_model, preprocess = _load_clip(device)
    clip_forward = _clip_forward_factory(clip_model, preprocess, device)
    corrupt_fn = _build_imagenet_corrupt_fn(cls_by_id)

    for corr in todo:
        chunks = []
        for i in range(0, len(ids), 128):
            imgs = corrupt_fn(ids[i:i+128], corr, sev)
            chunks.append(clip_forward(imgs).detach().cpu())
            if i % 12800 == 0:
                print(f"  [{corr}] {i}/{len(ids)}", flush=True)
        emb = torch.cat(chunks)
        torch.save({"clip_emb": emb, "ids": ids}, root / f"{corr}_sev{sev}.pt")
        print(f"[emb] {corr}_sev{sev} {tuple(emb.shape)} → cached", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Clean CLIP ViT-B/16 embeddings for Derm7pt train/val/test (dermoscopic).

Writes $DCBM_REPO/data/Embeddings/images_derm7pt_{split}_CLIP-ViT-B16.torch in the
upstream schema {image_id: [emb<512>, label_str]}. Clean pixels go through the SAME
Resize(256)+CenterCrop(224) as the corrupted cells (derm7pt.data.clean_image), so
clean↔corrupt differ only by the corruption, not by framing. Needs the staged
tree (DCBM_DERM7PT_DIR). Skip-if-exists per split.
"""
import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from corruptions.corruption_eval import _clip_forward_factory, _load_clip  # noqa: E402
from datasets.derm7pt.data import clean_image, image_path, read_manifest  # noqa: E402

DCBM_REPO = Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM"))
OUT = DCBM_REPO / "data" / "Embeddings"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", default="derm", choices=("derm", "clinic"))
    ap.add_argument("--batch-size", type=int, default=128)
    a = ap.parse_args()
    model, pre = _load_clip("cuda", clip_arch="ViT-B/16")
    fwd = _clip_forward_factory(model, pre, "cuda")
    suffix = "" if a.modality == "derm" else "-clinic"
    for split in ("train", "val", "test"):
        out = OUT / f"images_derm7pt{suffix}_{split}_CLIP-ViT-B16.torch"
        if out.exists():
            print(f"[skip] {out.name}")
            continue
        rows = read_manifest(split)
        emb = {}
        for s in range(0, len(rows), a.batch_size):
            b = rows[s:s + a.batch_size]
            z = fwd(torch.stack([torch.from_numpy(clean_image(image_path(r, a.modality))) for r in b]).numpy())
            emb.update({r["image_id"]: [z[k], r["label"]] for k, r in enumerate(b)})
        torch.save(emb, out)
        print(f"[{split}] {len(emb)} → {out}")

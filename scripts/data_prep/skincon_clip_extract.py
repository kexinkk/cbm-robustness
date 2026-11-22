#!/usr/bin/env python
"""Clean CLIP ViT-B/16 embeddings for SkinCon train/val/test.

$DCBM_REPO/data/Embeddings/images_skincon_{split}_CLIP-ViT-B16.torch, upstream schema
{image_id: [emb<512>, label_str]}. Same Resize(256)+CenterCrop(224) as the cells.
Needs DCBM_SKINCON_DIR (staged tar). Skip-if-exists per split.
"""
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from corruptions.corruption_eval import _clip_forward_factory, _load_clip  # noqa: E402
from datasets.skincon.data import clean_image, image_path, read_manifest  # noqa: E402

OUT = Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM")) / "data" / "Embeddings"

if __name__ == "__main__":
    model, pre = _load_clip("cuda", clip_arch="ViT-B/16")
    fwd = _clip_forward_factory(model, pre, "cuda")
    for split in ("train", "val", "test"):
        out = OUT / f"images_skincon_{split}_CLIP-ViT-B16.torch"
        if out.exists():
            print(f"[skip] {out.name}")
            continue
        rows, emb = read_manifest(split), {}
        for s in range(0, len(rows), 128):
            b = rows[s:s + 128]
            z = fwd(torch.stack([torch.from_numpy(clean_image(image_path(r))) for r in b]).numpy())
            emb.update({r["image_id"]: [z[k], r["label"]] for k, r in enumerate(b)})
        torch.save(emb, out)
        print(f"[{split}] {len(emb)} → {out}")

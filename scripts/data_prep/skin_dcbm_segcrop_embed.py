"""CLIP ViT-B/16 embed the Derm7pt / SkinCon SAM2 crops -> segcrop blob (mirror of
cub_segcrop_embed.py). Crops are read from the $TMPDIR-extracted crops tar
(DCBM_<DS>_SEG_OUT), the blob is written once to Segments/.

Schema: {crop_filename: [emb<512>, label_str]}; label = crop parent dir.
"""

from __future__ import annotations

import argparse
import glob
import os
import time
from pathlib import Path

import clip
import torch

from common.clip_embed import compute_embeddings_batched
from cbm.dcbm import skin


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(skin.DATASETS))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = skin.segcrop_file(a.dataset)
    if out.exists() and not a.overwrite:
        print(f"[skip] {out} exists")
        return 0
    root = Path(os.environ.get(f"DCBM_{a.dataset.upper()}_SEG_OUT",
                               skin.SEG_DIR / skin.crops_dirname(a.dataset))) / "crops"
    crops = sorted(glob.glob(str(root / "*" / "*.jpg")))
    print(f"found {len(crops)} crops under {root}")
    if not crops:
        raise RuntimeError("no crops")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, pre = clip.load("ViT-B/16", device=dev)
    model.eval()
    t0 = time.time()
    compute_embeddings_batched(crops, model, pre, out, dev, batch_size=a.batch_size)
    print(f"done {time.time()-t0:.1f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CLIP-ViT-B/16 image embeddings for CUB-200 train/val/test.

Writes three files into $DCBM_REPO/data/Embeddings/:
    images_CUB_{train,val,test}_CLIP-ViT-B16.torch
Schema per split: { basename: [embedding_tensor<512>, class_name_str] }
where class_name_str is the CUB class dir, e.g. "001.Black_footed_Albatross"
(DCBM's cub loader splits on "." for the readable name — utils/dcbm.py:128).

Note the PascalCase `CUB` (embeddings + subsets); segcrops use `CUB_200_2011`
(gotchas #6/#8). Splits come from the manifest lists, and images are read from
the tar-staged tree (DCBM_CUB_DIR=$TMPDIR/CUB_200_2011) — no loose image tree is walked.

Skip-if-exists per split. CUB is small (~12k imgs total) so all three splits
finish in minutes on one GPU.

Usage:
    python scripts/data_prep/cub_clip_extract.py                 # all splits
    python scripts/data_prep/cub_clip_extract.py --split train --overwrite
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import clip
import torch

REPO_SRC = Path(__file__).resolve().parents[2] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))
from common.clip_embed import compute_embeddings_batched, model_tag  # noqa: E402
from datasets.paths import EXPERIMENTS_DIR, cub_dir  # noqa: E402

DCBM_REPO = Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM"))
OUT_DIR = DCBM_REPO / "data" / "Embeddings"
SPLIT_DIR = EXPERIMENTS_DIR / "cub_baseline" / "splits"


def list_split_images(split: str) -> list[str]:
    """Map manifest rows to full image paths in the (staged) CUB tree.

    Manifest line: "<basename>\t<class_name>"; image lives at
    <cub_dir>/images/<class_name>/<basename>.
    """
    manifest = SPLIT_DIR / f"{split}.txt"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} not found — run cub_build_subsets / cub_make_val_split")
    images_root = cub_dir() / "images"
    if not images_root.exists():
        raise FileNotFoundError(
            f"{images_root} not found — stage the CUB tar to $TMPDIR and set DCBM_CUB_DIR"
        )
    paths = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        base, cls = line.split("\t")
        paths.append(str(images_root / cls / base))
    return sorted(paths)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "val", "test"], default=None)
    p.add_argument("--model", default="ViT-B/16")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--checkpoint-every", type=int, default=0)
    args = p.parse_args()

    model_name = args.model
    tag = model_tag(model_name)
    splits = [args.split] if args.split else ["train", "val", "test"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"device={device} torch={torch.__version__} cuda={torch.cuda.is_available()}")
    print(f"CUB root={cub_dir()}  OUT_DIR={OUT_DIR}  model={model_name} tag={tag}")

    print(f"loading CLIP {model_name}…")
    model, preprocess = clip.load(model_name, device=device)
    model.eval()

    for split in splits:
        out = OUT_DIR / f"images_CUB_{split}_{tag}.torch"
        if out.exists() and not args.overwrite:
            print(f"[skip] {out.name} exists (pass --overwrite)")
            continue
        paths = list_split_images(split)
        print(f"[{split}] {len(paths)} images → {out.name}")
        t0 = time.time()
        compute_embeddings_batched(
            paths, model, preprocess, out, device,
            batch_size=args.batch_size, checkpoint_every=args.checkpoint_every,
        )
        print(f"[{split}] done in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

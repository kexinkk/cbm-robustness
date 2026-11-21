"""CLIP-ViT-B/16 embed SAM2 crops for CUB-200.

Mirrors imagenet_segcrop_embed.py. The crops are read from a root the sbatch
points at $TMPDIR (the crops tar staged + extracted on local SSD), NOT the shared file system —
override via DCBM_CUB_SEG_OUT. The output segcrop blob is written to the
workspace (Segments/) as a single .torch file (one sequential write).

Globs:
    <DCBM_CUB_SEG_OUT>/crops/<class>/<stem>_OUT_CROP_<i>_X_.jpg
Writes:
    $DCBM_REPO/data/Segments/segcrop_CUB_200_2011_SAM2_CLIP-ViT-B16.torch

Dict schema: { crop_filename: [embedding_tensor<512>, class_name_str] }.
The class label is the crop's parent dir name (e.g. "001.Black_footed_Albatross");
DCBM's CUB loader reads the readable name via `.split(".")[1]` (dcbm.py:128).
"""

from __future__ import annotations

import argparse
import glob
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


DCBM_REPO = Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM"))
SEGMENTS_ROOT = DCBM_REPO / "data" / "Segments"
CROPS_ROOT = Path(os.environ.get("DCBM_CUB_SEG_OUT", SEGMENTS_ROOT / "CUB_200_2011_SAM2")) / "crops"


def list_crops() -> list[str]:
    if not CROPS_ROOT.exists():
        raise FileNotFoundError(
            f"crops dir {CROPS_ROOT} missing — run cub_sam2_extract.py first "
            "(and stage the crops tar to $TMPDIR)"
        )
    return sorted(glob.glob(str(CROPS_ROOT / "*" / "*.jpg")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ViT-B/16",
                    help="CLIP model name (default: ViT-B/16). E.g. RN50.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    MODEL_NAME = args.model
    MODEL_TAG = model_tag(MODEL_NAME)
    OUT_FILE = SEGMENTS_ROOT / f"segcrop_CUB_200_2011_SAM2_{MODEL_TAG}.torch"

    if OUT_FILE.exists() and not args.overwrite:
        print(f"[skip] {OUT_FILE} exists (pass --overwrite to regenerate)")
        return 0

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"device={device} torch={torch.__version__} cuda={torch.cuda.is_available()}")
    print(f"CROPS_ROOT={CROPS_ROOT}")

    crops = list_crops()
    print(f"found {len(crops)} crops")
    if not crops:
        raise RuntimeError("no crops found — SAM2 extraction produced 0 outputs")

    print(f"loading CLIP {MODEL_NAME}…")
    model, preprocess = clip.load(MODEL_NAME, device=device)
    model.eval()

    t0 = time.time()
    compute_embeddings_batched(
        crops, model, preprocess, OUT_FILE, device, batch_size=args.batch_size
    )
    print(f"done in {time.time()-t0:.1f}s → {OUT_FILE}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

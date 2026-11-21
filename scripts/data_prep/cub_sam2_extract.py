"""SAM2 segmentation on the CUB-200 concept subset (5994 train images).

Mirrors imagenet_sam2_extract.py. Deltas for CUB:
  1. No upsample monkey-patch — CUB JPEGs are full-res (typ. 300-500 px), so
     upstream `resize_image` (downsample-if->1024 else identity) is correct.
     (The patch in gotcha #2 is 32x32-CIFAR-specific; not needed here.)
  2. Source images come from the tar-staged CUB tree: cub_dir()/images/<class>/
     <basename>.jpg, where cub_dir() honors DCBM_CUB_DIR ($TMPDIR, set by
     stage_cub in _common.sh). Basenames don't embed the class (unlike ImageNet
     wnids), so class dirs are resolved from the train manifest.
  3. Crops are written to an OUT root that the sbatch points at $TMPDIR (local
     SSD), NOT the shared file system — the sbatch tars the result to the workspace afterwards.
     Override via DCBM_CUB_SEG_OUT. Default is a path on the shared file system.

Reads:
    $DCBM_REPO/data/Embeddings/subsets/CUB/CUB_rand_30.txt      (basenames)
    experiments/cub_baseline/splits/train.txt                  (basename\tclass)
    cub_dir()/images/<class>/<basename>.jpg                    (staged source)
Writes (under DCBM_CUB_SEG_OUT, default Segments/CUB_200_2011_SAM2):
    crops/<class>/<stem>_OUT_CROP_<i>_X_.jpg
    masks/<class>/<stem>_OUT_MASK_<i>_X_.jpg
    Segments/stats/CUB_200_2011_SAM2_STATS[_shardNofM].torch

Usage (single GPU smoke):
    python scripts/data_prep/cub_sam2_extract.py --shard-id 0 --shard-count 1
In-node 4-GPU (launched by the sbatch, one proc per GPU):
    SHARD_COUNT=4 SHARD_ID=0 CUDA_VISIBLE_DEVICES=0 python ...cub_sam2_extract.py &
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import tqdm

from datasets.paths import EXPERIMENTS_DIR, cub_dir


DCBM_REPO = Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM"))
SEGMENTS_ROOT = DCBM_REPO / "data" / "Segments"
SUBSET_FILE = DCBM_REPO / "data" / "Embeddings" / "subsets" / "CUB" / "CUB_rand_30.txt"
TRAIN_MANIFEST = EXPERIMENTS_DIR / "cub_baseline" / "splits" / "train.txt"
# Crops root — sbatch overrides to $TMPDIR/CUB_200_2011_SAM2 (local SSD).
OUT_PATH = Path(os.environ.get("DCBM_CUB_SEG_OUT", SEGMENTS_ROOT / "CUB_200_2011_SAM2"))
STATS_DIR = SEGMENTS_ROOT / "stats"
STATS_FILE = STATS_DIR / "CUB_200_2011_SAM2_STATS.torch"

SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"  # dot, not underscore (gotcha #4)
SAM2_CKPT = (
    SEGMENTS_ROOT / "scripts" / "utilities" / "segment_anything_2"
    / "checkpoints" / "sam2.1_hiera_large.pt"
)


def _install_upstream_import_path() -> None:
    scripts_dir = str(SEGMENTS_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)


def load_basename_to_class(manifest: Path) -> dict[str, str]:
    if not manifest.exists():
        raise FileNotFoundError(
            f"train manifest {manifest} missing — run cub_build_subsets.py first"
        )
    mapping: dict[str, str] = {}
    with open(manifest) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            base, cls = line.split("\t", 1)
            mapping[base] = cls
    return mapping


def build_subset_paths(subset_file: Path, images_root: Path,
                       base2cls: dict[str, str]) -> list[str]:
    if not subset_file.exists():
        raise FileNotFoundError(
            f"subset file {subset_file} missing — run cub_build_subsets.py first"
        )
    with open(subset_file) as f:
        basenames = [line.strip() for line in f if line.strip()]

    paths: list[str] = []
    missing: list[str] = []
    for name in basenames:
        cls = base2cls.get(name)
        if cls is None:
            missing.append(name)
            continue
        p = images_root / cls / name
        if p.exists():
            paths.append(str(p))
        else:
            missing.append(name)

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} subset basenames unresolved under {images_root} "
            f"(first few: {missing[:5]}). Is the CUB tree staged (DCBM_CUB_DIR)?"
        )
    return paths


def shard(items: list, shard_id: int, shard_count: int) -> list:
    return items[shard_id::shard_count]


def already_processed(img_path: str, out_path: Path) -> bool:
    ifolder = Path(img_path).parent.name
    istem = Path(img_path).stem
    crop_dir = out_path / "crops" / ifolder
    if not crop_dir.exists():
        return False
    for f in crop_dir.iterdir():
        if f.name.startswith(f"{istem}_OUT_CROP_"):
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard-id", type=int, default=int(os.environ.get("SHARD_ID", 0)))
    ap.add_argument("--shard-count", type=int, default=int(os.environ.get("SHARD_COUNT", 1)))
    ap.add_argument("--max-seconds", type=int,
                    default=int(os.environ.get("MAX_SECONDS", 0)),
                    help="Graceful time budget: stop at the next image boundary once "
                         "exceeded, so a chained short-partition segment persists its "
                         "crops (tarred by the sbatch) before the wall-clock kills it. "
                         "0 = no limit. Remaining images resume next segment.")
    args = ap.parse_args()

    _install_upstream_import_path()

    from utilities.SAM2 import generate_mask  # noqa: E402 — after sys.path tweak
    from sam2.build_sam import build_sam2  # noqa: E402

    if not SAM2_CKPT.exists():
        raise FileNotFoundError(f"SAM2 checkpoint not found at {SAM2_CKPT}")

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"device={device} torch={torch.__version__} cuda={torch.cuda.is_available()}")
    print(f"shard={args.shard_id}/{args.shard_count}")
    print(f"OUT_PATH={OUT_PATH}")

    images_root = cub_dir() / "images"
    base2cls = load_basename_to_class(TRAIN_MANIFEST)
    all_paths = build_subset_paths(SUBSET_FILE, images_root, base2cls)
    my_paths = shard(all_paths, args.shard_id, args.shard_count)
    print(f"subset: {len(all_paths)} total, {len(my_paths)} this shard")

    OUT_PATH.mkdir(parents=True, exist_ok=True)
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    # Pre-create every class dir (exist_ok) so the 4 in-node shards don't race
    # inside generate_mask's `if not exists: makedirs` check.
    classes = sorted({Path(p).parent.name for p in all_paths})
    for cls in classes:
        (OUT_PATH / "crops" / cls).mkdir(parents=True, exist_ok=True)
        (OUT_PATH / "masks" / cls).mkdir(parents=True, exist_ok=True)

    dataset_label = "cub"

    print("loading SAM2…")
    sam2 = build_sam2(SAM2_CONFIG, str(SAM2_CKPT), device=device, apply_postprocessing=False)
    sam2 = sam2.to(device)

    stats: dict = {}
    total_no_masks = 0
    total_img_wo_masks: list = []
    t0 = time.time()

    stopped_early = False
    for img_path in tqdm.tqdm(my_paths, desc="SAM2"):
        if args.max_seconds and (time.time() - t0) > args.max_seconds:
            print(f"[budget] {args.max_seconds}s reached — stopping at image boundary; "
                  "remaining images resume next segment", flush=True)
            stopped_early = True
            break
        if already_processed(img_path, OUT_PATH):
            continue
        out = generate_mask(
            sam2, img_path, str(OUT_PATH),
            create_stats=True, create_segments=True,
            dataset_name=dataset_label,
        )
        if out is None:
            continue
        s, ipath, no_masks_count, img_wo_masks = out
        stats[ipath] = s
        total_no_masks += no_masks_count
        total_img_wo_masks += img_wo_masks

    elapsed = time.time() - t0
    per = elapsed / max(1, len(my_paths))
    print(f"shard done in {elapsed:.1f}s ({per:.2f}s/img), no-mask: {total_no_masks}")

    shard_stats_file = (
        STATS_FILE if args.shard_count == 1
        else STATS_DIR / f"CUB_200_2011_SAM2_STATS_shard{args.shard_id}of{args.shard_count}.torch"
    )
    stats["total_no_masks_count"] = total_no_masks
    stats["total_img_wo_masks"] = total_img_wo_masks
    if shard_stats_file.exists():
        prior = torch.load(shard_stats_file, weights_only=False)
        prior.update(stats)
        stats = prior
    torch.save(stats, shard_stats_file)
    print(f"stats → {shard_stats_file} ({len(stats)} entries)")

    # Completion marker (travels in the crops tar) so a chained no-op segment can
    # detect "this shard is fully done" and exit fast instead of reloading SAM2.
    if not stopped_early:
        marker = OUT_PATH / f".shard{args.shard_id}of{args.shard_count}.done"
        marker.write_text(f"{len(my_paths)} imgs, {per:.2f}s/img\n")
        print(f"[done] shard {args.shard_id} complete → {marker.name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

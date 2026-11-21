"""Parse the CUB-200-2011 official split; write split lists + DCBM concept subset.

Reads the metadata files from a *staged* CUB tree (DCBM_CUB_DIR -> $TMPDIR),
not a loose image tree. Only small .txt
metadata files are read here; no image bytes are touched.

CUB has ~30 train images/class, so upstream's `rand_50` is impossible. We take
min(CAP, class_count) per class from the *train* split. CAP=30 by default; with
~30/class this is effectively the full train set per class. Named `CUB_rand_30`
to avoid implying 50.

Inputs (under DCBM_CUB_DIR = .../CUB_200_2011/):
    images.txt              <image_id> <path under images/>
    train_test_split.txt    <image_id> <is_training 0|1>
    image_class_labels.txt  <image_id> <class_id>
    classes.txt             <class_id> <class_name>

Outputs:
    experiments/cub_baseline/splits/train.txt   <basename>\t<class_name>
    experiments/cub_baseline/splits/test.txt    <basename>\t<class_name>
    $DCBM_REPO/data/Embeddings/subsets/CUB/CUB_rand_30.txt   <basename> per line

Usage:
    python scripts/data_prep/cub_build_subsets.py
    python scripts/data_prep/cub_build_subsets.py --cap 30 --overwrite
"""

from __future__ import annotations

import argparse
import os
import random
from collections import defaultdict
from pathlib import Path

from datasets.paths import EXPERIMENTS_DIR, cub_dir

DCBM_REPO = Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM"))
SUBSET_DIR = DCBM_REPO / "data" / "Embeddings" / "subsets" / "CUB"  # PascalCase (gotcha #6/#8)
SPLIT_DIR = EXPERIMENTS_DIR / "cub_baseline" / "splits"
SEED = 42
EXPECTED_CLASSES = 200
EXPECTED_IMAGES = 11788


def _read_pairs(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open() as f:
        for line in f:
            k, v = line.strip().split(" ", 1)
            out[k] = v
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=30, help="max train imgs/class for the DCBM subset")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = cub_dir()
    if not (root / "images.txt").exists():
        raise FileNotFoundError(
            f"{root}/images.txt not found. Stage the tar to $TMPDIR and set "
            "DCBM_CUB_DIR, or extract under DATA_DIR/CUB_200_2011 (login-node "
            "debug only — never for a real run)."
        )

    id_to_path = _read_pairs(root / "images.txt")          # id -> "001.Class/xxx.jpg"
    id_to_train = _read_pairs(root / "train_test_split.txt")  # id -> "0"|"1"
    id_to_cls = _read_pairs(root / "image_class_labels.txt")   # id -> class_id
    cls_to_name = _read_pairs(root / "classes.txt")            # class_id -> "001.Class"

    n = len(id_to_path)
    if n != EXPECTED_IMAGES:
        print(f"[warn] expected {EXPECTED_IMAGES} images, got {n}")
    if len(cls_to_name) != EXPECTED_CLASSES:
        raise ValueError(f"expected {EXPECTED_CLASSES} classes, got {len(cls_to_name)}")

    train_by_cls: dict[str, list[str]] = defaultdict(list)
    test_lines: list[str] = []
    train_lines: list[str] = []
    for img_id, rel in id_to_path.items():
        base = Path(rel).name
        cls_name = cls_to_name[id_to_cls[img_id]]
        if id_to_train[img_id] == "1":
            train_by_cls[cls_name].append(base)
            train_lines.append(f"{base}\t{cls_name}")
        else:
            test_lines.append(f"{base}\t{cls_name}")

    # DCBM concept subset: min(cap, class_count) per class, deterministic.
    random.seed(SEED)
    subset: list[str] = []
    for cls_name in sorted(train_by_cls):
        imgs = sorted(train_by_cls[cls_name])
        take = min(args.cap, len(imgs))
        subset.extend(random.sample(imgs, take))

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    subset_file = SUBSET_DIR / f"CUB_rand_{args.cap}.txt"

    if subset_file.exists() and not args.overwrite:
        print(f"[skip] {subset_file} exists (pass --overwrite)")
        return 0

    (SPLIT_DIR / "train.txt").write_text("\n".join(sorted(train_lines)) + "\n")
    (SPLIT_DIR / "test.txt").write_text("\n".join(sorted(test_lines)) + "\n")
    subset_file.write_text("\n".join(subset) + "\n")

    per_cls = [len(v) for v in train_by_cls.values()]
    print(f"train={len(train_lines)}  test={len(test_lines)}  classes={len(train_by_cls)}")
    print(f"train/class: min={min(per_cls)} max={max(per_cls)} (cap={args.cap})")
    print(f"[write] {SPLIT_DIR}/{{train,test}}.txt")
    print(f"[write] {subset_file}  ({len(subset)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

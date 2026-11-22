"""SkinCon (Daneshjou et al., NeurIPS'22 D&B) — Fitzpatrick17k part, 

Images: the 3,230 usable SkinCon-annotated Fitz17k images, md5-verified
(data/skincon/skincon_fitz17k.tar → fitz17k_images/<md5>.jpg), staged to
$TMPDIR by the sbatch (DCBM_SKINCON_DIR=$TMPDIR). DDI (656) is the held-out
skin-tone control and is added only once AIMI access lands — never in train/test.

Protocol (2026-09-28):
- task label: malignant vs non_malignant from Fitz17k `three_partition_label`
  (malignant 479 / benign 431 + non-neoplastic 2,320) — all 3,230 kept, 14.8 %
  positive; sorted-class order → malignant=0, non_malignant=1
- split: 80/20 stratified by label (seed 42) → train/test; val = 10 % of train,
  stratified (seed 42), for λ selection only
- concepts: the 48 SkinCon labels kept per image; the 22 with ≥50 positives are
  the SL-CBM / PCBM-CAV / concept-accuracy set (CONCEPTS_GE50)
- image id = Fitz17k md5hash
- clean pixels: Resize(256)+CenterCrop(224), identical framing to the cells
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

from datasets.derm7pt.data import clean_image, generate_cell_from_paths  # noqa: F401
from datasets.paths import REPO_ROOT

WS_DIR = Path(os.environ.get("DCBM_SKINCON_WS",
                             "data/skincon"))
SPLIT_DIR = REPO_ROOT / "experiments" / "skincon_baseline" / "splits"
SEED, TEST_FRAC, VAL_FRAC = 42, 0.20, 0.10
BASE_COLS = ["image_id", "label", "three_partition_label", "fitzpatrick_scale"]


def skincon_dir() -> Path:
    d = os.environ.get("DCBM_SKINCON_DIR")
    if not d:
        raise RuntimeError("DCBM_SKINCON_DIR unset — stage skincon_fitz17k.tar to $TMPDIR first")
    return Path(d)


def _rows(meta_dir: Path):
    fz = {r["md5hash"]: r for r in csv.DictReader(open(meta_dir / "fitzpatrick17k.csv"))}
    ann = [r for r in csv.DictReader(open(meta_dir / "annotations_fitzpatrick17k.csv"))
           if r["Do not consider this image"] != "1"]
    concepts = [c for c in ann[0] if c not in ("", "ImageID", "Do not consider this image")]
    out = []
    for r in ann:
        md5 = r["ImageID"].removesuffix(".jpg")
        f = fz[md5]
        out.append({"image_id": md5,
                    "label": "malignant" if f["three_partition_label"] == "malignant" else "non_malignant",
                    "three_partition_label": f["three_partition_label"],
                    "fitzpatrick_scale": f["fitzpatrick_scale"],
                    **{c: r[c] for c in concepts}})
    return out, concepts


def _strat_split(rows, frac, seed):
    import random
    rng = random.Random(seed)
    a, b = [], []
    for lab in sorted({r["label"] for r in rows}):
        grp = sorted((r for r in rows if r["label"] == lab), key=lambda r: r["image_id"])
        rng.shuffle(grp)
        k = round(len(grp) * frac)
        b += grp[:k]
        a += grp[k:]
    return a, b


def build_manifests(meta_dir: Path = WS_DIR / "meta", out_dir: Path = SPLIT_DIR) -> dict:
    rows, concepts = _rows(meta_dir)
    trainval, test = _strat_split(rows, TEST_FRAC, SEED)
    train, val = _strat_split(trainval, VAL_FRAC, SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = BASE_COLS + concepts
    for name, part in (("train", train), ("val", val), ("test", test)):
        with open(out_dir / f"{name}.tsv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
            w.writeheader()
            w.writerows(sorted(part, key=lambda r: r["image_id"]))
    ge50 = [c for c in concepts if sum(r[c] == "1" for r in rows) >= 50]
    (out_dir / "concepts_ge50.txt").write_text("\n".join(ge50) + "\n")
    return {"train": len(train), "val": len(val), "test": len(test), "n_concepts_ge50": len(ge50)}


def read_manifest(split: str) -> list[dict]:
    return list(csv.DictReader(open(SPLIT_DIR / f"{split}.tsv"), delimiter="\t"))


def concepts_ge50() -> list[str]:
    return (SPLIT_DIR / "concepts_ge50.txt").read_text().split("\n")[:-1]


def image_path(row: dict) -> Path:
    return skincon_dir() / "fitz17k_images" / f"{row['image_id']}.jpg"


def generate_cell(cfg: dict, corruption: str, severity: int, out: Path) -> None:
    rows = read_manifest(cfg.get("eval_split", "test"))
    generate_cell_from_paths(cfg, {r["image_id"]: image_path(r) for r in rows},
                             corruption, severity, out)

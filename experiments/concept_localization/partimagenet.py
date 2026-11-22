"""E12 PartImageNet population + paths (added 2026-11-08 Package A).
numpy / json / yaml only (imported by write_pixels.py and gt_partimagenet.py in the project env).

PartImageNet is LOCALIZATION GROUND TRUTH ONLY, never accuracy: every image is an ImageNet (ILSVRC2012) train
JPEG and lies in our ImageNet train or val split, so every deployed head was fit or selected on it
(data/raw/partimagenet/INVENTORY.md "ImageNet provenance").

Population `partimagenet_valtest_minus_pool`: PartImageNet_Seg val + test (1,206 + 2,408), minus the ids of the
50k DCBM SAM2 / xfamily fit / CFM train-cell pool (ImageNet_rand_50.txt; set-equal to the other two per the
inventory), minus images without a whole-object annotation (all-background masks). Order: val then test, each by
file name. Label = in1k index in sorted-wnid order (= every ImageNet family's convention, checked on the
ImageNet RQ2 meta.json). Root = $DCBM_PARTIMAGENET_DIR (the $TMPDIR-staged PartImageNet/), else the extracted tree.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CFG = yaml.safe_load((HERE / "config.yaml").read_text())["datasets"]["partimagenet"]
SPLITS = ("val", "test")
USE_NOTE = ("PartImageNet = localization ground truth only, never accuracy: all images are ImageNet train JPEGs "
            "inside our ImageNet train / val split (heads fit or selected on them); acc is logged for the record only.")


def root() -> Path:
    env = os.environ.get("DCBM_PARTIMAGENET_DIR")
    return Path(env) if env else REPO / CFG["root"] / "extracted" / "PartImageNet"


def tar_path() -> Path:
    return REPO / CFG["root"] / "archives" / "PartImageNet_Seg_extracted.tar"


def inventory() -> dict:
    return json.loads((REPO / CFG["root"] / "inventory.json").read_text())


def split_json(split: str, whole: bool) -> dict:
    sub = f"{split}_whole" if whole else split
    return json.loads((root() / "annotations" / sub / f"{split}.json").read_text())


def part_categories() -> list[dict]:
    """[{id, name, supercategory}] x 40, ids 0..39 (the part PNG values; 40 = background)."""
    return inventory()["categories_part"]


def supercategories() -> list[str]:
    seen: list[str] = []
    for c in part_categories():
        if c["supercategory"] not in seen:
            seen.append(c["supercategory"])
    return seen


def parts_of(sc: str) -> list[dict]:
    """Part categories of one supercategory in id order; local label l = position + 1."""
    return [c for c in part_categories() if c["supercategory"] == sc]


def pool_ids() -> set[str]:
    p = Path(os.path.expanduser(CFG["pool_ids"]))
    return set(p.read_text().split())


def population() -> dict:
    """{ids, classes (wnid), split, y (in1k idx), supercategory, dropped{pool, no_whole_annotation}}."""
    inv = inventory()
    lab = inv["wnid_label_index"]
    sc_of = {w: next(iter(v)) for w, v in inv["wnid_supercat_part"].items()}
    pool = pool_ids()
    ids, split, dropped = [], [], {"pool": [], "no_whole_annotation": []}
    for s in SPLITS:
        w = split_json(s, whole=True)
        has = {a["image_id"] for a in w["annotations"]}
        for im in sorted(w["images"], key=lambda r: r["file_name"]):
            fn = im["file_name"]
            if fn in pool:
                dropped["pool"].append(f"{s}/{fn}")
            elif im["id"] not in has:
                dropped["no_whole_annotation"].append(f"{s}/{fn}")
            else:
                ids.append(fn); split.append(s)
    assert len(set(ids)) == len(ids)
    classes = [i.split("_")[0] for i in ids]
    return {"ids": ids, "classes": classes, "split": split, "y": [int(lab[c][0]) for c in classes],
            "supercategory": [sc_of[c] for c in classes], "dropped": dropped}


def image_path(split: str, image_id: str) -> Path:
    return root() / "images" / split / image_id


def mask_paths(split: str, image_id: str) -> tuple[Path, Path]:
    """(part PNG, whole PNG)."""
    stem = Path(image_id).stem
    return root() / "annotations" / split / f"{stem}.png", root() / "annotations" / f"{split}_whole" / f"{stem}.png"

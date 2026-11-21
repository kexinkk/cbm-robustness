"""CUB attribute concepts for PCBM-CAV (added 2026-10-03 PCBM primary = CAV).

Reproduces the concept data behind the PCBM fork's `cub_concept_loaders`
(data/concept_loaders.py + data/cub.py::get_concept_dicts), which reads Koh et
al.'s `class_attr_data_10/train.pkl`: per-image `attribute_label` = the image's
CLASS-level label after majority voting, keeping attributes positive in >= 10
classes (-> 112 attributes on Koh's split). Koh's pkls are not on disk, so the
same rule is recomputed from raw CUB (`image_attribute_labels.txt`) on OUR train
split (experiments/cub_baseline/splits/train.txt, 5394 images): no test image
enters the vote or the CAVs.

Vote (Koh, CBM repo generate_new_data.get_class_attributes_data): per class and
attribute count present/absent over train images, skipping labels marked
"not visible" (is_present = 0 with certainty = 1); label = majority, ties -> 1.

ATTRIBUTE SET : Koh et al.'s fixed 112-attribute list
(`KOH_112`, 0-based into the 312; the list hard-coded by the CBM/CEM loaders as "attributes
selected by the original CBM paper") so the concept set matches the PCBM / SL-CBM / CEM
literature. Labels are still the class-level vote on OUR train split. Re-applying Koh's
>= 10-classes rule on our split instead gives 107 attributes, 106 of them in KOH_112
(threshold-edge differences from the split); kept as `attr_set="rule"` for reference.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from datasets.cub_parts import META, _tables, attribute_names
from datasets.paths import EXPERIMENTS_DIR

MIN_CLASS_COUNT = 10
KOH_112 = [1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44, 45, 50, 51, 53, 54, 56, 57,
           59, 63, 64, 69, 70, 72, 75, 80, 84, 90, 91, 93, 99, 101, 106, 110, 111, 116, 117, 119, 125,
           126, 131, 132, 134, 145, 149, 151, 152, 153, 157, 158, 163, 164, 168, 172, 178, 179, 181,
           183, 187, 188, 193, 194, 196, 198, 202, 203, 208, 209, 211, 212, 213, 218, 220, 221, 225,
           235, 236, 238, 239, 240, 242, 243, 244, 249, 253, 254, 259, 260, 262, 268, 274, 277, 283,
           289, 292, 293, 294, 298, 299, 304, 305, 308, 309, 310, 311]


def class_attribute_labels(train_files: list[str] | None = None, min_class_count: int = MIN_CLASS_COUNT,
                           attr_set: str = "koh112"):
    """Returns (kept attribute indices [A] (0-based into the 312), class names [200],
    class_label [200, A] uint8). Classes = CUB class dir names, sorted."""
    if train_files is None:
        rows = (EXPERIMENTS_DIR / "cub_baseline" / "splits" / "train.txt").read_text().splitlines()
        train_files = [r.split("\t")[0] for r in rows if r.strip()]
    idx_to_file, file_to_idx, _, _ = _tables()
    train_idx = {file_to_idx[Path(f).name] for f in train_files}
    cls_of = {i: rel.split("/")[0] for i, rel in idx_to_file.items()}
    classes = sorted(set(cls_of.values()))
    cpos = {c: k for k, c in enumerate(classes)}
    counts = np.zeros((len(classes), 312, 2), dtype=np.int64)
    lab = META / "CUB_200_2011" / "attributes" / "image_attribute_labels.txt"
    for line in lab.read_text().splitlines():
        parts = line.split()
        i, a, present, cert = int(parts[0]), int(parts[1]) - 1, int(parts[2]), int(parts[3])
        if i not in train_idx or (present == 0 and cert == 1):
            continue
        counts[cpos[cls_of[i]], a, present] += 1
    label = (counts[:, :, 1] >= counts[:, :, 0]).astype(np.uint8)       # ties -> 1
    label[(counts.sum(-1) == 0)] = 0
    if attr_set == "koh112":
        keep = np.array(KOH_112)
    elif attr_set == "rule":
        keep = np.flatnonzero(label.sum(0) >= min_class_count)
    else:
        raise ValueError(attr_set)
    return keep, classes, label[:, keep]


def kept_attribute_names(keep) -> list[str]:
    names = attribute_names()
    return [names[i] for i in keep]

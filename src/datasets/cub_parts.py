"""CUB-200-2011 localization ground truth in the corruption-cell frame
(added 2026-10-03, concept localization).

Source files (extracted once from raw/CUB_200_2011.tgz into DATA_DIR/raw/cub_meta):
    parts/parts.txt, parts/part_locs.txt   15 keypoints / image, visibility flag
    bounding_boxes.txt                     x, y, w, h (original pixels)
    images.txt                             "<class>/<file>" per image index
    attributes.txt                         312 "has_<part>::<value>" names

Frame: every corruption cell (and the clean condition) is
Resize(256) + CenterCrop(224) of the original image
(`cub_corruption_eval._cub_clean_image`). `to_crop_frame` reproduces
torchvision's size/offset arithmetic exactly, so keypoints land on the pixels
the maps explain. Coordinates outside the crop are kept but marked `in_crop`.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from datasets.paths import DATA_DIR

META = DATA_DIR / "raw" / "cub_meta"
CROP, RESIZE = 224, 256

PARTS = ["back", "beak", "belly", "breast", "crown", "forehead", "left eye", "left leg",
         "left wing", "nape", "right eye", "right leg", "right wing", "tail", "throat"]

# attribute "has_<group>::..." -> CUB part names it refers to (both sides for paired parts).
ATTR_GROUP_TO_PARTS = {
    "bill": ["beak"], "wing": ["left wing", "right wing"], "upperparts": ["back", "nape", "crown"],
    "underparts": ["belly", "breast", "throat"], "breast": ["breast"], "back": ["back"],
    "tail": ["tail"], "upper_tail": ["tail"], "under_tail": ["tail"], "head": ["crown", "forehead", "nape"],
    "throat": ["throat"], "eye": ["left eye", "right eye"], "forehead": ["forehead"],
    "nape": ["nape"], "belly": ["belly"], "leg": ["left leg", "right leg"], "crown": ["crown"],
    # whole-body attributes (size, shape, primary_color) have no single part
}


def to_crop_frame(xy: np.ndarray, W: int, H: int) -> np.ndarray:
    """Original-pixel (x, y) -> Resize(256)+CenterCrop(224) pixel coords."""
    short, long = (W, H) if W <= H else (H, W)
    new_short, new_long = RESIZE, int(RESIZE * long / short)
    Wn, Hn = (new_short, new_long) if W <= H else (new_long, new_short)
    left, top = int(round((Wn - CROP) / 2.0)), int(round((Hn - CROP) / 2.0))
    out = np.asarray(xy, dtype=np.float64).copy()
    out[..., 0] = out[..., 0] * Wn / W - left
    out[..., 1] = out[..., 1] * Hn / H - top
    return out


@lru_cache(maxsize=1)
def _tables():
    root = META / "CUB_200_2011"
    idx_to_file = {}
    for line in (root / "images.txt").read_text().splitlines():
        i, rel = line.split(" ", 1)
        idx_to_file[int(i)] = rel
    file_to_idx = {Path(r).name: i for i, r in idx_to_file.items()}
    locs = np.zeros((len(idx_to_file) + 1, 15, 3))
    for line in (root / "parts" / "part_locs.txt").read_text().splitlines():
        i, p, x, y, v = line.split()
        locs[int(i), int(p) - 1] = (float(x), float(y), float(v))
    boxes = np.zeros((len(idx_to_file) + 1, 4))
    for line in (root / "bounding_boxes.txt").read_text().splitlines():
        i, x, y, w, h = line.split()
        boxes[int(i)] = (float(x), float(y), float(w), float(h))
    return idx_to_file, file_to_idx, locs, boxes


def attribute_names() -> list[str]:
    return [l.split(" ", 1)[1] for l in (META / "attributes.txt").read_text().splitlines()]


def attribute_parts(name: str) -> list[str]:
    """CUB parts an attribute name refers to ([] for whole-body attributes)."""
    group = name.split("::")[0].removeprefix("has_")
    group = group.replace("_color", "").replace("_shape", "").replace("_pattern", "").replace("_length", "")
    return ATTR_GROUP_TO_PARTS.get(group, [])


def image_gt(image_file: str, W: int, H: int) -> dict:
    """GT for one image in the crop frame.
    keypoints [15,2], visible [15] (CUB flag AND inside the crop), bbox [x0,y0,x1,y1] clipped."""
    _, file_to_idx, locs, boxes = _tables()
    i = file_to_idx[Path(image_file).name]
    kp = to_crop_frame(locs[i, :, :2], W, H)
    in_crop = (kp[:, 0] >= 0) & (kp[:, 0] < CROP) & (kp[:, 1] >= 0) & (kp[:, 1] < CROP)
    vis = (locs[i, :, 2] > 0) & in_crop
    x, y, w, h = boxes[i]
    b = to_crop_frame(np.array([[x, y], [x + w, y + h]]), W, H).clip(0, CROP)
    return {"keypoints": kp.astype(np.float32), "visible": vis, "bbox": b.reshape(-1).astype(np.float32)}


# --- text concepts -> part group (LF-CBM / PCBM-mmL / CFM names; 2026-10-03) ---------
import re  # noqa: E402

TEXT_GROUP_KEYWORDS = {
    "head": ["bill", "beak", "head", "crown", "crest", "eye", "eyes", "face", "throat", "neck",
             "nape", "cheek", "cheeks", "forehead", "ear", "ears", "mask", "eyebrow", "eyering",
             "chin", "malar", "lores", "eyeline", "eyestripe"],
    "wing": ["wing", "wings", "wingtip", "wingtips", "wingbar", "wingbars", "shoulder", "shoulders",
             "primaries", "coverts", "secondaries", "underwing"],
    "tail": ["tail", "tails", "rump", "undertail"],
    "leg": ["leg", "legs", "foot", "feet", "toe", "toes", "claw", "claws", "talon", "talons"],
    "body": ["back", "breast", "belly", "chest", "underparts", "upperparts", "underside",
             "undersides", "flank", "flanks", "mantle", "abdomen", "underbelly", "sides"],
}


def text_concept_group(name: str) -> str:
    """Part-group label for a concept phrase: one group ('head'), several joined by
    '+' ('head+body', any of them counts as a hit), or 'object' (whole-bird /
    colour / shape phrase with no part word)."""
    words = set(re.findall(r"[a-z]+", name.lower()))
    groups = sorted(g for g, kws in TEXT_GROUP_KEYWORDS.items() if words & set(kws))
    return "+".join(groups) if groups else "object"


def group_part_indices(label: str, part_group: dict) -> list[int]:
    """Keypoint indices for a (possibly '+'-joined) group label."""
    gs = set(label.split("+"))
    return [PARTS.index(p) for p, g in part_group.items() if g in gs]

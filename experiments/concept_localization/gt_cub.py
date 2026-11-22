#!/usr/bin/env python
"""CUB ground truth for RQ3 (added 2026-10-20). CPU, about a minute.

Per image of the RQ2 population, in the Resize(256) + CenterCrop(224) frame of the stored pixels:
  obj_mask   bird segmentation (cub_segmentations.tgz, Farrell et al.; soft PNG, foreground = >= 128)
  part_seg   0 = background, 1..5 = PART_GROUPS: bird pixels assigned to the group of the nearest
             VISIBLE keypoint (Voronoi split of the mask). CUB has keypoints, not part masks, so these
             segments approximate the part annotations CFM's locality / consistency / impurity assume.
  keypoints / visible / bbox  (cub_parts.image_gt, as v1)
  prior      mean obj_mask over the population: the dataset prior baseline map
Writes cub/gt.pt.

    python gt_cub.py
"""
from __future__ import annotations

import io
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import exp_common as C  # noqa: E402
from datasets.cub_parts import PARTS, image_gt  # noqa: E402

PART_GROUPS = ["head", "wing", "tail", "leg", "body"]
PART_GROUP = {"beak": "head", "crown": "head", "forehead": "head", "left eye": "head", "right eye": "head",
              "nape": "head", "throat": "head", "left wing": "wing", "right wing": "wing", "tail": "tail",
              "left leg": "leg", "right leg": "leg", "back": "body", "belly": "body", "breast": "body"}
KP_GROUP = np.array([PART_GROUPS.index(PART_GROUP[p]) + 1 for p in PARTS])     # keypoint -> 1..5


def main() -> None:
    M = C.meta("cub")
    ids, classes = M["ids"], M["classes"]
    want = {f"segmentations/{c}/{Path(i).stem}.png": k for k, (i, c) in enumerate(zip(ids, classes))}
    tf = T.Compose([T.Resize(256), T.CenterCrop(224)])
    obj = np.zeros((len(ids), 224, 224), bool)
    sizes = {}
    with tarfile.open(C.REPO / C.CFG["datasets"]["cub"]["seg_tgz"]) as t:
        for mem in t:
            k = want.get(mem.name)
            if k is None:
                continue
            with Image.open(io.BytesIO(t.extractfile(mem).read())) as im:
                sizes[k] = im.size
                obj[k] = np.asarray(tf(im.convert("L"))) >= 128
    assert len(sizes) == len(ids), f"{len(ids) - len(sizes)} masks missing"
    yy, xx = np.mgrid[:224, :224]
    part = np.zeros_like(obj, dtype=np.uint8)
    kps, vis, bbox = [], [], []
    for k, i in enumerate(ids):
        g = image_gt(i, *sizes[k])
        kps.append(g["keypoints"]); vis.append(g["visible"]); bbox.append(g["bbox"])
        v = np.flatnonzero(g["visible"])
        if len(v) == 0:
            continue
        d = (xx[None] - g["keypoints"][v, 0, None, None]) ** 2 + (yy[None] - g["keypoints"][v, 1, None, None]) ** 2
        part[k] = np.where(obj[k], KP_GROUP[v][d.argmin(0)], 0)
    gt = {"ids": ids, "obj_mask": torch.from_numpy(obj), "part_seg": torch.from_numpy(part), "part_groups": PART_GROUPS,
          "keypoints": torch.tensor(np.stack(kps)), "visible": torch.tensor(np.stack(vis)), "bbox": torch.tensor(np.stack(bbox)),
          "prior": torch.from_numpy(obj.mean(0).astype(np.float32))}
    torch.save(gt, HERE / "cub" / "gt.pt")
    present = [(part == g).any((1, 2)).mean() for g in range(1, 6)]
    print(f"[gt] cub: mask area share {obj.mean():.3f}, images with part: "
          + ", ".join(f"{n} {p:.2f}" for n, p in zip(PART_GROUPS, present)))


if __name__ == "__main__":
    main()

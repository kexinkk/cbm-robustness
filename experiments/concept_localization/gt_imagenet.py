#!/usr/bin/env python
"""ImageNet object ground truth for RQ2 (added 2026-10-20). CPU, seconds.

ILSVRC2012 val boxes (ILSVRC2012_bbox_val_v3.tgz, one XML per val image, original pixels) mapped
into the RQ2 frame Resize(256) + CenterCrop(224) (= the ImageNet-C frame, our clean crop), with
torchvision's own size / offset arithmetic. Several boxes per image are kept as a union mask.
Writes imagenet/gt.pt = {ids, boxes (list of [m,4] x0,y0,x1,y1), box_mask [n,224,224] bool,
n_boxes [n], box_frac [n] (mask area / image), obj_mask (= box_mask), prior (mean box mask; v2 baseline)}.

    python gt_imagenet.py
"""
from __future__ import annotations

import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
import exp_common as C  # noqa: E402

S, CROP = 256, 224


def to_frame(box: np.ndarray, W: int, H: int) -> np.ndarray:
    """[m,4] original-pixel boxes -> RQ2 crop frame, clipped to the crop."""
    if W <= H:      # torchvision Resize(int): short side -> S, long side -> int(S * long / short)
        nw, nh = S, int(S * H / W)
    else:
        nw, nh = int(S * W / H), S
    sx, sy = nw / W, nh / H
    left, top = int(round((nw - CROP) / 2.0)), int(round((nh - CROP) / 2.0))
    b = box.astype(np.float64) * [sx, sy, sx, sy] - [left, top, left, top]
    return b.clip(0, CROP).astype(np.float32)


def main() -> None:
    M = C.meta("imagenet")
    ids = M["ids"]
    want = {Path(i).stem: k for k, i in enumerate(ids)}
    found: dict[int, tuple] = {}
    with tarfile.open(C.REPO / C.CFG["datasets"]["imagenet"]["bbox_tgz"]) as tf:
        for mem in tf:
            stem = Path(mem.name).stem
            if stem not in want:
                continue
            root = ET.parse(tf.extractfile(mem)).getroot()
            W, H = int(root.find("size/width").text), int(root.find("size/height").text)
            bx = np.array([[float(o.find(f"bndbox/{t}").text) for t in ("xmin", "ymin", "xmax", "ymax")]
                           for o in root.findall("object")])
            found[want[stem]] = (to_frame(bx, W, H), [o.find("name").text for o in root.findall("object")])
    assert len(found) == len(ids), f"{len(ids) - len(found)} images without boxes"
    ar = np.arange(CROP)
    boxes, masks = [], np.zeros((len(ids), CROP, CROP), bool)
    for k in range(len(ids)):
        b, names = found[k]
        assert set(names) == {M["classes"][k]}, (ids[k], names, M["classes"][k])
        boxes.append(torch.tensor(b))
        for x0, y0, x1, y1 in b:
            masks[k] |= ((ar[:, None] >= y0) & (ar[:, None] < y1)) & ((ar[None] >= x0) & (ar[None] < x1))
    out = HERE / "imagenet" / "gt.pt"
    out.parent.mkdir(exist_ok=True)
    gt = {"ids": ids, "boxes": boxes, "box_mask": torch.from_numpy(masks),
          "n_boxes": torch.tensor([len(b) for b in boxes]), "box_frac": torch.from_numpy(masks.mean((1, 2))),
          "obj_mask": torch.from_numpy(masks),                        # v2 name (same as box_mask)
          "prior": torch.from_numpy(masks.mean(0).astype(np.float32))}  # dataset prior baseline map
    torch.save(gt, out)
    print(f"[gt] {out}: {len(ids)} images, boxes/img mean {gt['n_boxes'].float().mean():.2f}, "
          f"box area share mean {gt['box_frac'].mean():.3f}, empty masks {int((gt['box_frac'] == 0).sum())}")


if __name__ == "__main__":
    main()

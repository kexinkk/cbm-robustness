#!/usr/bin/env python
"""E12 PartImageNet ground truth (added 2026-11-08 Package A step 3). CPU, minutes.

Localization ground truth only, never accuracy (ImageNet train JPEGs; partimagenet.USE_NOTE).
Per image of the population (meta.json order), in the pixel frame Resize(256) + CenterCrop(224), masks
resized NEAREST with the same transform:
  obj_mask        *_whole PNG value != 158
  part_seg        part PNG (40 = background) remapped to 1..P, P = the parts of the image's supercategory
                  (local label l = position in that supercategory's part list, partimagenet.parts_of);
                  a part with < min_part_px pixels after the crop is set to background (dropped, counted)
  supercategory   [n] index into supercategories; part_group_names {sc: [part names]}; part_global [n,6]
                  (global part id of local channel 0..5, -1 = none)
  prior           mean obj_mask (object bar); part_prior {sc: [P,224,224]} mean local part masks over the
                  images of that supercategory (locality floor, compute_metrics.py)
Writes partimagenet/gt.pt.

    python gt_partimagenet.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

HERE = Path(__file__).resolve().parent
import exp_common as C  # noqa: E402
import partimagenet as PI  # noqa: E402

DS = "partimagenet"


def main() -> None:
    M = C.meta(DS)
    smoke = len(M["ids"]) < len(json.loads((C.px_dir(DS) / "meta.json").read_text())["ids"])
    ids, split, scs = M["ids"], M["split"][:len(M["ids"])], M["supercategory"][:len(M["ids"])]
    SC = PI.supercategories()
    local = {sc: {c["id"]: j + 1 for j, c in enumerate(PI.parts_of(sc))} for sc in SC}
    names = {sc: [c["name"] for c in PI.parts_of(sc)] for sc in SC}
    gid = {sc: [-1] + [c["id"] for c in PI.parts_of(sc)] for sc in SC}
    nmin = C.ds_cfg(DS)["min_part_px"]
    tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.NEAREST), T.CenterCrop(224)])
    n = len(ids)
    obj = np.zeros((n, 224, 224), bool)
    part = np.zeros((n, 224, 224), np.uint8)
    foreign, dropped, kept = 0, Counter(), Counter()
    for k, (i, s, sc) in enumerate(zip(ids, split, scs)):
        pp, wp = PI.mask_paths(s, i)
        with Image.open(PI.image_path(s, i)) as im:
            size = im.size
        with Image.open(wp) as w, Image.open(pp) as p:
            assert w.size == size and p.size == size, (i, size, w.size, p.size)
            wa, pa = np.asarray(tf(w.convert("L"))), np.asarray(tf(p.convert("L")))
        obj[k] = wa != 158
        lut = np.zeros(256, np.uint8)
        for g, l in local[sc].items():
            lut[g] = l
        other = (pa != 40) & (lut[pa] == 0)
        foreign += int(other.sum())
        seg = lut[pa]
        for l in range(1, len(local[sc]) + 1):
            m = seg == l
            c = int(m.sum())
            if 0 < c < nmin:
                seg[m] = 0
                dropped[names[sc][l - 1]] += 1
            elif c >= nmin:
                kept[names[sc][l - 1]] += 1
        part[k] = seg
    sc_idx = torch.tensor([SC.index(s) for s in scs])
    part_global = torch.tensor([gid[s] + [-1] * (6 - len(gid[s])) for s in scs])
    part_t = torch.from_numpy(part)
    part_prior = {}
    for j, sc in enumerate(SC):
        rows = sc_idx == j
        if rows.any():
            part_prior[sc] = torch.stack([(part_t[rows] == l).float().mean(0) for l in range(1, len(names[sc]) + 1)])
    gt = {"ids": ids, "split": split, "obj_mask": torch.from_numpy(obj), "part_seg": part_t,
          "supercategory": sc_idx, "supercategories": SC, "part_group_names": names, "part_global": part_global,
          "prior": torch.from_numpy(obj.mean(0).astype(np.float32)), "part_prior": part_prior,
          "min_part_px": nmin, "dropped_parts": dict(dropped), "kept_parts": dict(kept),
          "foreign_part_px": foreign, "use": PI.USE_NOTE, "kind": "partimagenet_parts"}
    out = HERE / DS / ("gt_smoke.pt" if smoke else "gt.pt")
    out.parent.mkdir(exist_ok=True)
    torch.save(gt, out)
    empty = int((~gt["obj_mask"].flatten(1).any(1)).sum())
    noparts = int((part_t.flatten(1).max(1).values == 0).sum())
    print(f"[gt] {out}: n={n}, obj area share {obj.mean():.3f}, empty obj masks after crop {empty}, "
          f"images without a kept part {noparts}, foreign-supercategory part px {foreign}")
    print(f"[gt] parts kept (image, part) pairs {sum(kept.values())}, dropped < {nmin} px {sum(dropped.values())}: {dict(dropped)}")


if __name__ == "__main__":
    main()

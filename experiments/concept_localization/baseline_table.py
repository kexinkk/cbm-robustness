#!/usr/bin/env python
"""RQ2 R2-9: one no-image baseline table per dataset (added 2026-10-25). CPU.

Rows: prior map, centre Gaussian sigma 40 / 56 / 80 px, uniform map (compute_metrics.baselines(extended)),
the random-direction LeGrad map set (cub/legrad_random), and every model's clean value from its
localization.json (all map sets on disk, incl. the R2 controls). Columns: class IoU, precision-IoU, Dice,
top-20 % in object; CUB adds locality / consistency / impurity. Writes <ds>/baselines_extended.json and
<ds>/baseline_table.md (CUB, ImageNet: the datasets with object GT).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE)]
from compute_metrics import baselines  # noqa: E402

OBJ = ("iou", "prec_iou", "dice", "top20_in_obj")
PART = ("locality", "consistency", "impurity")
BASE = ("prior", "centre40", "centre", "centre80", "uniform")

for ds in ("cub", "imagenet"):
    b = baselines(torch.load(HERE / ds / "gt.pt"), extended=True)
    (HERE / ds / "baselines_extended.json").write_text(json.dumps(b, indent=1))
    cols = OBJ + (PART if ds == "cub" else ())
    rows = {("centre56" if nm == "centre" else nm): {c: b.get(f"{nm}_{c}") for c in cols} for nm in BASE}
    for p in sorted(HERE.glob(f"{ds}/*/localization.json")):
        cl = json.loads(p.read_text())["clean"]
        rows[p.parent.name] = {c: cl.get(f"class_{c}" if c in OBJ else c) for c in cols}
    fmt = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
    md = ["| map | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    md += [f"| {k} | " + " | ".join(fmt(v[c]) for c in cols) + " |" for k, v in rows.items()]
    (HERE / ds / "baseline_table.md").write_text("\n".join(md) + "\n")
    print(f"## {ds}\n" + "\n".join(md) + "\n", flush=True)

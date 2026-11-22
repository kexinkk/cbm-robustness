#!/usr/bin/env python
"""Pick lambda per ImageNet family from the sweep: argmax of the held-out CORRUPTED validation accuracy of
lpr (summary['val_heldout']['corrupt']['lpr']); the production lambda 1e-4 enters via the _ctrl run.
Writes /workspace/logs/selected_lambda.json and prints the table. Never looks at test numbers."""
import json, sys
from pathlib import Path
R = Path("/workspace/dcbm-robustness/experiments/post_hoc_adaptation_xfamily/recovery/imagenet")
out = {}
for fam in sys.argv[1:] or ["cfm", "lfcbm", "salfcbm"]:
    rows = []
    for f in sorted(R.glob(f"{fam}_l2_*.json")) + [R / f"{fam}_ctrl.json"]:
        if not f.exists(): continue
        d = json.load(open(f)); v = d.get("val_heldout") or {}
        if "corrupt" not in v: continue
        rows.append((float(d["run_config"]["lpr_l2_reg"]), v["corrupt"]["lpr"], v["clean"]["lpr"], f.name))
    rows.sort()
    for l2, vc, vcl, n in rows: print(f"{fam:8s} l2={l2:<8g} val_corrupt={vc:.4f} val_clean={vcl:.4f}  {n}")
    if rows:
        best = max(rows, key=lambda r: r[1]); out[fam] = best[0]; print(f"{fam:8s} -> {best[0]:g}")
Path("/workspace/logs/selected_lambda.json").write_text(json.dumps(out, indent=2)); print(out)

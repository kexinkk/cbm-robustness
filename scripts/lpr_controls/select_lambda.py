#!/usr/bin/env python
"""Pick lambda per family from the sweep: argmax of the held-out CORRUPTED validation accuracy of lpr
(summary['val_heldout']['corrupt']['lpr']); the production lambda 1e-4 enters via the _ctrl run when it has
val_heldout (ImageNet _ctrl runs are full-pool, so only the sweep files carry it). Never looks at test numbers.
    select_lambda.py                     -> imagenet, cfm lfcbm salfcbm -> /workspace/logs/selected_lambda.json
    select_lambda.py <ds> <fam> [fam..]  -> /workspace/logs/selected_lambda_<ds>.json (imagenet -> selected_lambda.json)"""
import json, sys
from pathlib import Path
ds = sys.argv[1] if len(sys.argv) > 1 else "imagenet"
fams = sys.argv[2:] or ["cfm", "lfcbm", "salfcbm"]
R = Path("/workspace/dcbm-robustness/experiments/post_hoc_adaptation_xfamily/recovery") / ds
out_path = Path("/workspace/logs") / ("selected_lambda.json" if ds == "imagenet" else f"selected_lambda_{ds}.json")
out = json.loads(out_path.read_text()) if out_path.exists() else {}
for fam in fams:
    rows = []
    for f in sorted(R.glob(f"{fam}_l2_*.json")) + [R / f"{fam}_ctrl.json"]:
        if not f.exists(): continue
        d = json.load(open(f)); v = d.get("val_heldout") or {}
        if "corrupt" not in v: continue
        rows.append((float(d["run_config"]["lpr_l2_reg"]), v["corrupt"]["lpr"], v["clean"]["lpr"], f.name))
    rows.sort()
    for l2, vc, vcl, n in rows: print(f"{ds}/{fam:8s} l2={l2:<8g} val_corrupt={vc:.4f} val_clean={vcl:.4f}  {n}")
    if rows:
        best = max(rows, key=lambda r: r[1]); out[fam] = best[0]; print(f"{ds}/{fam:8s} -> {best[0]:g}")
out_path.write_text(json.dumps(out, indent=2)); print(out_path, out)

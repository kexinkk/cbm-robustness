#!/usr/bin/env python
"""Print every <fam>_ctrl / _final json next to its production <fam>.json: clean, sev-3, grid mean, held-out val."""
import glob, json, os, sys
R = sys.argv[1] if len(sys.argv) > 1 else "recovery"
for ds in sorted(os.listdir(R)):
    for f in sorted(glob.glob(f"{R}/{ds}/*_ctrl.json") + glob.glob(f"{R}/{ds}/*_final_*.json") + glob.glob(f"{R}/{ds}/*_vast_gate.json")):
        d = json.load(open(f)); fam = d["family"]; pf = f"{R}/{ds}/{fam}.json"
        ref = json.load(open(pf)) if os.path.exists(pf) else None
        print(f"== {os.path.basename(f)}  K={d['K']}  sevs={d['severities']}  l2={d['run_config']['lpr_l2_reg']}")
        for m, v in d["methods"].items():
            rm = ref["methods"].get(m) if ref else None
            rs = f"  | prod clean={ref['clean'][m]:.4f} sev3={rm['sev3']:.4f}" if rm else ""
            vh = (d.get("val_heldout") or {}).get("corrupt", {}).get(m)
            print(f"   {m:13s} clean={d['clean'][m]:.4f} sev3={v.get('sev3', float('nan')):.4f} "
                  f"mean={sum(v.values())/len(v):.4f} val_corr={vh}{rs}")

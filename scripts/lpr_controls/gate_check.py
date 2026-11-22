#!/usr/bin/env python
"""G0: the Vast gate run must reproduce the production imagenet cfm b0 / lpr numbers (sev 3, 5 + clean)."""
import json
from pathlib import Path
R = Path("/workspace/dcbm-robustness/experiments/post_hoc_adaptation_xfamily/recovery/imagenet")
a, b = json.load(open(R / "cfm.json")), json.load(open(R / "cfm_vast_gate.json"))
worst = 0.0
for m in ("b0", "restd", "cr", "lpr", "cr_lpr"):
    for s in ("sev3", "sev5"):
        d = abs(a["methods"][m][s] - b["methods"][m][s]); worst = max(worst, d)
        print(f"{m:8s} {s} prod={a['methods'][m][s]:.4f} vast={b['methods'][m][s]:.4f} |d|={d:.4f}")
    d = abs(a["clean"][m] - b["clean"][m]); worst = max(worst, d)
    print(f"{m:8s} clean prod={a['clean'][m]:.4f} vast={b['clean'][m]:.4f} |d|={d:.4f}")
print("GATE", "PASS" if worst <= 0.001 else "FAIL", f"worst |d|={worst:.4f}")

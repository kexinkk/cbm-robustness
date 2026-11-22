#!/usr/bin/env python
"""Array dispatcher: task t -> compute_metrics.py --dataset DS --family FAM (12 tasks, 2026-10-30)."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TASKS = [(d, f) for d in ["skincon", "derm7pt"] for f in ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"]]

if __name__ == "__main__":
    t = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SHARD_ID", 0))
    ds, fam = TASKS[t]
    print(f"[metrics] task {t}: {ds} {fam}", flush=True)
    sys.exit(subprocess.call([sys.executable, str(REPO / "experiments/concept_localization/compute_metrics.py"),
                              "--dataset", ds, "--family", fam], cwd=REPO))

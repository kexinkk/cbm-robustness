"""DCBM baseline (sweep -> best val AUC -> 3 seeds) for this dataset; logic in
src/cbm/dcbm/skin_baseline.py.

    python experiments/<ds>_baseline/run_dcbm.py --phase all
"""
import argparse
from pathlib import Path

import yaml

from cbm.dcbm.skin_baseline import run

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["sweep", "replicate", "all"], default="all")
    a = ap.parse_args()
    raise SystemExit(run(yaml.safe_load((HERE / "config.yaml").read_text()), HERE, a.phase))

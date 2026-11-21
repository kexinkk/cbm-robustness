#!/usr/bin/env python
"""Per-concept shift: per-concept shift d_k (+ sev-3 holdout twin). --bank selects
the concept source (cav|mm|mmL); outputs are <bank>_ prefixed. Not exercised by
the stage-3c clean baseline; wired for later RQ stages."""
import argparse
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from cbm.pcbm.concept_shift import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", choices=["cav", "mm", "mmL"], default="cav")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    cfg["bank"] = args.bank
    run(cfg, HERE)

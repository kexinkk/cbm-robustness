#!/usr/bin/env python
"""RQ1: stage-wise propagation over all 50 cells (resumable)."""
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from cbm.cfm.propagation import run_cells

if __name__ == "__main__":
    run_cells(yaml.safe_load((HERE / "config.yaml").read_text()), HERE)

"""CIFAR-10 test-time re-standardization -- thin shim over the imagenet runner.

Loads experiments/imagenet_test_time_restandardization/run_restandardization.py
by path and rebinds its experiment-root globals to this directory, so config,
per-cell results, grid, and summary all live here. Same CLI contract:

    --cell-index N / SHARD_ID env   one cell -> results/<cell>.json
    --aggregate                     -> grid/grid.parquet + summary.json
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "imagenet_test_time_restandardization" / "run_restandardization.py"

spec = importlib.util.spec_from_file_location("restd_base", BASE)
mod = importlib.util.module_from_spec(spec)
sys.modules["restd_base"] = mod
spec.loader.exec_module(mod)

# Rebind the experiment root: load_cfg/aggregate/main read these at call time.
mod.HERE = HERE
mod.RESULTS_DIR = HERE / "results"
mod.GRID_DIR = HERE / "grid"

if __name__ == "__main__":
    mod.main()

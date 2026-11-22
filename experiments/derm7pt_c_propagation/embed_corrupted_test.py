#!/usr/bin/env python
"""Embed all 50 Derm7pt corrupted test cells (or one via --task-id). Skip-if-exists."""
import argparse
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from datasets.derm7pt.data import generate_cell  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, default=-1, help="one cell (0-49)")
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nshards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    a = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    cells = [(c, s) for c in resolve_corruptions(cfg["corruption_set"]) for s in cfg["severities"]]
    todo = [cells[a.task_id]] if a.task_id >= 0 else cells[a.shard::a.nshards]
    for c, s in todo:
        generate_cell(cfg, c, s, REPO / cfg["corrupted_test_dir"] / f"{c}_s{s}.pt")

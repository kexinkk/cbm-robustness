#!/usr/bin/env python
"""Embed corrupted CUB-200 test cells (50-task SLURM array) → shared cache.

CUB has no distributed CUB-C, so every cell (4 Hendrycks-natural + 6 sensor) is
synthesised in-memory from the clean 224-res CUB image, then CLIP ViT-B/16
encoded. The saved payload z(x_corrupted) is backbone-only and family-agnostic,
so this ONE array feeds BOTH the LF-CBM and PCBM CUB propagation points (they
diverge only after z). Output goes to cfg["corrupted_test_dir"] — the shared
cache both configs read.

Determinism: pin PYTHONHASHSEED=0 (the per-image corruption mask seed is
hash((image_id, corruption, severity))), matching the DCBM cub_c_propagation
cells so the corruption realizations are identical. Skip-if-exists per cell.

Clean CUB pixels are read from DCBM_CUB_DIR (a locally staged copy of the image tree).
"""
import argparse
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from cbm.lfcbm.cells import generate_cub_cell

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int,
                    default=int(os.environ.get("SLURM_ARRAY_TASK_ID", -1)))
    ap.add_argument("--split", choices=["test", "train"], default="test",
                    help="train: corrupted-train cells for the disjoint-pool d_k (data/train_cells/cub)")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    if args.task_id >= 0:
        generate_cub_cell(cfg, HERE, args.task_id, split=args.split)
    else:
        for t in range(50):
            generate_cub_cell(cfg, HERE, t, split=args.split)

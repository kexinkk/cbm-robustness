"""SLURM array dispatcher — maps SLURM_ARRAY_TASK_ID → one cell of a stage.

Reuses scripts/slurm/extract_gpu.sbatch (execs `$@`, exports SLURM_ARRAY_TASK_ID).

    # stage 0: full-test corrupted-emb cache, 1 corruption/task  (10 tasks, staged sbatch)
    sbatch -p gpu_h100_short,gpu_a100_short -t 0:25:00 --array=0-9 \
        scripts/slurm/tta_conda_robust_emb.sbatch
    # stage 1: bases (robust512 reduced bank + source-stats; full-arm dcbm source-stats)  (12 tasks)
    sbatch -p gpu_h100_short,gpu_a100_short -t 0:30:00 --array=0-11 scripts/slurm/extract_gpu.sbatch \
        python experiments/tta_conda_robust/dispatch.py --stage base
    # stage 2: CONDA adaptation, both arms                        (390 tasks)
    sbatch -p gpu_h100_short,gpu_a100_short -t 0:20:00 --array=0-389 scripts/slurm/extract_gpu.sbatch \
        python experiments/tta_conda_robust/dispatch.py --stage adapt

--idx overrides the env for local single-cell testing.
"""
from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp_common as common  # noqa: E402

CFG = common.load_cfg()
CBMS = list(CFG["cbms"].keys())
CORRS = list(CFG["corruptions"])
SEEDS = list(CFG["seeds"])
ARMS = list(CFG["arms"].keys())                       # ["full", "robust512"]
CSA_DEMO_CBM = CFG["feasibility"].get("full_bank_csa_demo_cbm")


def arm_methods(arm: str, cbm: str) -> list[str]:
    """Runnable methods for one (arm, cbm). Full-bank CSA is a DCBM-only failure
    demo (cond# ~6.7e11, runnable via pinvh); LF-CBM/PCBM full-bank CSA is
    structurally infeasible (rank ≤ D=512; 84 GB precisions) and is not enumerated."""
    runnable = list(CFG["arms"][arm]["methods_runnable"])
    if arm == "full" and cbm == CSA_DEMO_CBM and "csa" not in runnable:
        runnable = runnable + ["csa"]
    return runnable


def cells(stage: str):
    if stage == "emb":
        return [(c,) for c in CORRS]                 # full-test emb, one per corruption
    if stage == "base":
        # robust512: reduced bank + head refit + source-stats per (cbm, seed).
        # full: source-stats only, and only for the CSA-demo CBM (full LPA needs no base).
        out = []
        for arm in ARMS:
            for cbm in CBMS:
                if arm == "full" and cbm != CSA_DEMO_CBM:
                    continue
                out += [(arm, cbm, s) for s in SEEDS]
        return out
    if stage == "adapt":
        out = []
        for arm in ARMS:
            for cbm in CBMS:
                for m in arm_methods(arm, cbm):
                    for corr in CORRS:
                        for s in SEEDS:
                            out.append((arm, cbm, m, corr, s))
        return out
    raise ValueError(stage)


def cmd_for(stage: str, cell) -> list[str]:
    py = sys.executable
    if stage == "emb":
        (corr,) = cell
        return [py, str(HERE / "cache_emb.py"), "--corruption", corr]
    if stage == "base":
        arm, cbm, seed = cell
        return [py, str(HERE / "build_base.py"), "--arm", arm, "--cbm", cbm,
                "--seed", str(seed), "--skip_existing"]
    arm, cbm, method, corr, seed = cell
    return [py, str(HERE / "run_conda.py"), "--arm", arm, "--cbm", cbm, "--method", method,
            "--corruption", corr, "--seed", str(seed), "--skip_existing"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("emb", "base", "adapt"))
    ap.add_argument("--idx", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    grid = cells(args.stage)
    idx = args.idx if args.idx is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    if idx >= len(grid):
        print(f"[dispatch] idx {idx} >= {len(grid)} cells for stage {args.stage} — nothing to do")
        return
    cell = grid[idx]
    cmd = cmd_for(args.stage, cell)
    print(f"[dispatch] stage={args.stage} idx={idx}/{len(grid)} cell={cell}\n  {' '.join(cmd)}", flush=True)
    if args.dry_run:
        return
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

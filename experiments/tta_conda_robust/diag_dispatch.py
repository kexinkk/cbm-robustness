"""Diagnostic SLURM array — P1 (N reconciliation) + P2 (CSA lr/anchor fix).

Writes to adapt_<tag>/ dirs so nothing in the main adapt/ results is clobbered.
Reuses the cached CLIP embeddings + clean_split .torch (no stage-0 re-run) → I/O-light.

    sbatch -p gpu_h100_short,gpu_a100_short -t 0:20:00 --array=0-47 \
        scripts/slurm/extract_gpu.sbatch \
        python experiments/tta_conda_robust/diag_dispatch.py
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp_common as common  # noqa: E402

CFG = common.load_cfg()
CORRS = list(CFG["corruptions"])
SEEDS = list(CFG["seeds"])


def cells():
    out = []
    # P1 — DCBM full-bank LPA at N=1000 (1/class) to reconcile our +1.5pp vs prior +3.4pp.
    for corr in CORRS:
        for s in SEEDS:
            out.append(dict(arm="full", cbm="dcbm", method="lpa", corr=corr, seed=s,
                            extra=["--n_adapt_per_class", "1", "--out_tag", "n1000"]))
    # P2 — robust-512 CSA lr/anchor sweep to fix the runaway projection (pcbm −27.7, dcbm −9.6).
    # LF-CBM is already near-no-op (−0.7) so it is not swept. gaussian_noise, seed 0.
    grid = [(lr, f) for lr in ("1e-4", "1e-5", "1e-6") for f in ("0.1", "1.0", "10.0")]
    for cbm in ("pcbm_mmL", "dcbm"):
        for (lr, f) in grid:
            out.append(dict(arm="robust512", cbm=cbm, method="csa", corr="gaussian_noise", seed=0,
                            extra=["--csa_lr_override", lr, "--frob_override", f,
                                   "--out_tag", f"csa_l{lr}_f{f}"]))
    return out


def cmd_for(c) -> list[str]:
    return [sys.executable, str(HERE / "run_conda.py"), "--arm", c["arm"], "--cbm", c["cbm"],
            "--method", c["method"], "--corruption", c["corr"], "--seed", str(c["seed"]),
            "--skip_existing", *c["extra"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    grid = cells()
    idx = args.idx if args.idx is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    if idx >= len(grid):
        print(f"[diag] idx {idx} >= {len(grid)} — nothing to do"); return
    cmd = cmd_for(grid[idx])
    print(f"[diag] {idx}/{len(grid)} {grid[idx]}\n  {' '.join(cmd)}", flush=True)
    if args.dry_run:
        return
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

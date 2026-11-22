"""Diagnostic SLURM array — pseudo-label fix + source decomposition.

Tests the two audit findings (2026-08-17):
  H1 "TTA recovers"       — is LPA gain genuine, or CLIP-ZS distillation capped
                            at the ZS ceiling? → compare pseudo={zs,head,ensemble}
                            and read `gain_over_zs_full` (>0 ⇒ beats distillation).
  H2 "robust set helps"   — is the robust-vs-full gap a concept effect or just a
                            depressed baseline? → same modes, both arms, read
                            `delta_full` at matched pseudo mode.

Writes to adapt_plfix_<mode>/ so nothing in the main adapt/ is clobbered. Reuses
cached CLIP embeddings + existing bases (no stage-0/1 re-run). seed 0 only.

    sbatch -p gpu_h100_short,gpu_a100_short -t 0:25:00 --array=0-53 \
        scripts/slurm/extract_gpu.sbatch \
        python experiments/tta_conda_robust/plfix_dispatch.py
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

CBMS = ("dcbm", "lfcbm", "pcbm_mmL")
CORRS = ("gaussian_noise", "fog", "motion_blur")
MODES = ("ensemble", "zs", "head")
ARMS = ("robust512", "full")
SEED = 0


def cells():
    out = []
    for mode in MODES:
        for arm in ARMS:
            for cbm in CBMS:
                for corr in CORRS:
                    out.append(dict(arm=arm, cbm=cbm, method="lpa", corr=corr,
                                    seed=SEED, mode=mode))
    return out


def cmd_for(c) -> list[str]:
    return [sys.executable, str(HERE / "run_conda.py"), "--arm", c["arm"], "--cbm", c["cbm"],
            "--method", c["method"], "--corruption", c["corr"], "--seed", str(c["seed"]),
            "--pseudo", c["mode"], "--out_tag", f"plfix_{c['mode']}", "--skip_existing"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    grid = cells()
    idx = args.idx if args.idx is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    if idx >= len(grid):
        print(f"[plfix] idx {idx} >= {len(grid)} — nothing to do"); return
    cmd = cmd_for(grid[idx])
    print(f"[plfix] {idx}/{len(grid)} {grid[idx]}\n  {' '.join(cmd)}", flush=True)
    if args.dry_run:
        return
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

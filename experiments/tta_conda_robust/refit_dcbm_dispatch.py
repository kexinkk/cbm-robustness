"""One-off: force-rebuild the DCBM robust-512 base (Adam refit fix) for one seed.

The old reduced head used SGD lr=1e-4 (never converged, clean val ~0.47 vs
deployed 0.72). `_fit_logistic_l1` now mirrors the deployed Adam + val-early-stop
recipe. This rebuilds bank+head+source-stats WITHOUT --skip_existing so the stale
head is overwritten. Array index = seed.

    sbatch -p gpu_h100_short,gpu_a100_short -t 0:30:00 --array=0-2 \
        scripts/slurm/extract_gpu.sbatch \
        python experiments/tta_conda_robust/refit_dcbm_dispatch.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    seed = int(os.environ.get("SLURM_ARRAY_TASK_ID", sys.argv[1] if len(sys.argv) > 1 else 0))
    cmd = [sys.executable, str(HERE / "build_base.py"),
           "--arm", "robust512", "--cbm", "dcbm", "--seed", str(seed)]  # no --skip_existing
    print(f"[refit_dcbm] seed={seed}\n  {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

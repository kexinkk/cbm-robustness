"""Phase 5 S3-V3 — stability-aware column reweight on the V1 head.

Loads `s_k` (global stability vector) from the Phase-4-prime leaderboard
JSON and applies column reweight to S3-V1's trained head. Closed-form,
no GPU/training. Single-gate architecture (one global s_k; the cross-dataset rank agreement of s_k was 0.83 CIFAR-10 / 0.88 ImageNet).

+ §2.4.

Output:
    experiments/post_hoc_adaptation/v3/<ds>/{head.pt, summary.json}

Usage:
    python run_reweight.py --dataset cifar10
    python run_reweight.py --dataset imagenet --no_renorm_rows
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from recovery.retrain.reweight import apply_reweight  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("cifar10", "imagenet"))
    parser.add_argument(
        "--v1_head_path", default=None,
        help="Path to S3-V1 trained head.pt. Defaults to "
             "`experiments/post_hoc_adaptation/v1/<ds>/sev3/head.pt`.",
    )
    parser.add_argument(
        "--leaderboard_path", default=None,
        help="Phase-4-prime leaderboard.json path. Defaults to "
             "`experiments/per_concept_leaderboard/<ds>/leaderboard.json`.",
    )
    parser.add_argument(
        "--out_dir", default=None,
        help="Output dir. Defaults to `experiments/post_hoc_adaptation/v3/<ds>/`.",
    )
    parser.add_argument(
        "--no_renorm_rows", action="store_true",
        help="Disable row-renormalisation (default = renormalise to preserve "
             "row L2 norm of V1; ablation option to inspect raw column reweight).",
    )
    args = parser.parse_args()

    dataset = args.dataset

    v1_head_path = Path(args.v1_head_path) if args.v1_head_path else (
        REPO_ROOT / "experiments" / "post_hoc_adaptation" / "v1"
        / dataset / "sev3" / "head.pt"
    )
    if not v1_head_path.exists():
        raise FileNotFoundError(
            f"S3-V1 head missing: {v1_head_path}. "
            "Run run_pooled.py first."
        )

    leaderboard_path = Path(args.leaderboard_path) if args.leaderboard_path else (
        REPO_ROOT / "experiments" / "per_concept_leaderboard"
        / dataset / "leaderboard.json"
    )
    if not leaderboard_path.exists():
        raise FileNotFoundError(
            f"Leaderboard missing: {leaderboard_path}. "
            "Run experiments/per_concept_leaderboard/run.py first."
        )

    out_dir = Path(args.out_dir) if args.out_dir else (
        REPO_ROOT / "experiments" / "post_hoc_adaptation" / "v3" / dataset
    )

    t0 = time.time()
    summary = apply_reweight(
        dataset=dataset,
        v1_head_path=v1_head_path,
        leaderboard_path=leaderboard_path,
        out_dir=out_dir,
        renorm_rows=not args.no_renorm_rows,
    )
    print(f"[s3v3] done in {round(time.time() - t0, 1)}s — {out_dir}")


if __name__ == "__main__":
    main()

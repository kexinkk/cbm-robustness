"""Phase 5 S3-V1 — corruption-agnostic single-head retrain.

Pools per-image activations (clean + corrupted at `--train_severity`) from
the pair cache and retrains the linear head. Closed-form logistic regression
by default; short SGD (warm-start from Phase-1 head) via config or CLI.

+ §2.3.

Output:
    experiments/post_hoc_adaptation/v1/<ds>/{head.pt, summary.json}

Severity-extrapolation usage (§2.3):
    # Train on sev=3 only (the default); eval grid runs separately over sev∈{1..5}
    python run_pooled.py --dataset cifar10 --train_severity 3

    # Compare to training on multiple severities pooled
    python run_pooled.py --dataset cifar10 --train_severities 1,3,5
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datasets.paths import CHECKPOINT_DIR  # noqa: E402
from cbm.dcbm.persistence import load_cbm_artifacts  # noqa: E402
from recovery import fit_pooled  # noqa: E402
from common.seeding import set_all_seeds  # noqa: E402


def _resolve_cache_root(cfg: dict, override: str | None) -> Path:
    if override:
        return Path(override)
    p = REPO_ROOT / cfg["cache"]["root"]
    if not p.exists():
        raise FileNotFoundError(
            f"cache root {p} missing — run pair-gen jobs first"
        )
    return p


def _parse_severities(arg: str) -> tuple[int, ...]:
    return tuple(int(s) for s in arg.split(","))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("cifar10", "imagenet"))
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    parser.add_argument(
        "--train_severity", type=int, default=None,
        help="Single training severity. Defaults to config.default_train_severity (3). "
             "Use --train_severities for multi-severity pooled training.",
    )
    parser.add_argument(
        "--train_severities", default=None,
        help="Comma-separated training severities (overrides --train_severity). "
             "Example: --train_severities 1,3,5",
    )
    parser.add_argument(
        "--method", default=None,
        help="Override config.head_retrain.method ('logistic_regression' or 'short_sgd').",
    )
    parser.add_argument(
        "--out_dir", default=None,
        help="Override default output dir (`experiments/post_hoc_adaptation/v1/<ds>/`).",
    )
    parser.add_argument("--cache_root", default=None)
    parser.add_argument(
        "--bank_ckpt", default=None,
        help="Checkpoint dir name under CHECKPOINT_DIR (default <dataset>_baseline). "
             "Pair with a corrupt-bank cache_root to retrain the head in that bank's space.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    seed = int(cfg.get("seed", 42))
    set_all_seeds(seed)

    dataset = args.dataset
    device = cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"

    # Severity resolution.
    if args.train_severities is not None:
        train_severities = _parse_severities(args.train_severities)
    elif args.train_severity is not None:
        train_severities = (args.train_severity,)
    else:
        train_severities = (int(cfg["default_train_severity"]),)
    print(f"[s3v1] train_severities={train_severities}")

    cache_root = _resolve_cache_root(cfg, args.cache_root)
    print(f"[s3v1] cache_root={cache_root}")

    art_dir = CHECKPOINT_DIR / (args.bank_ckpt or f"{dataset}_baseline")
    print(f"[s3v1] bank_ckpt={art_dir.name}")
    artifacts = load_cbm_artifacts(art_dir, device="cpu")  # keep on cpu, only need state
    print(f"[s3v1] artifacts loaded; K={artifacts['manifest']['n_clusters']} "
          f"C={artifacts['manifest']['num_classes']}")

    # Method + hyperparams.
    method = args.method or cfg["head_retrain"]["method"]
    l2_reg = float(cfg["head_retrain"].get("l2_reg", 1.0e-4))
    sgd = cfg["head_retrain"].get("sgd", {})
    sgd_epochs = int(sgd.get("epochs", 10))
    sgd_lr = float(sgd.get("lr", 1.0e-4))
    sgd_batch_size = int(sgd.get("batch_size", 512))

    # Output dir — tag with train_severities for severity-extrapolation sweeps.
    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        sev_tag = "sev" + "_".join(str(s) for s in train_severities)
        out_dir = REPO_ROOT / "experiments" / "post_hoc_adaptation" / "v1" / dataset / sev_tag

    t0 = time.time()
    summary = fit_pooled(
        dataset=dataset, artifacts=artifacts,
        cache_root=cache_root, out_dir=out_dir,
        train_severities=train_severities,
        method=method,
        sgd_epochs=sgd_epochs, sgd_lr=sgd_lr, sgd_batch_size=sgd_batch_size,
        l2_reg=l2_reg, seed=seed, device=device,
    )
    summary["wall_seconds"] = round(time.time() - t0, 1)
    print(f"[s3v1] done in {summary['wall_seconds']}s — {out_dir}")


if __name__ == "__main__":
    main()

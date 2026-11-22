"""Phase 5 S3-V2 — per-family heads + family detector.

Two artefacts in one runner:
  (a) 10 per-family heads — one trained on `D_clean ∪ ⋃_s D_corrupt^{(f, s)}`
      for each corruption family f
  (b) family-detector MLP — classifies which corruption family produced an
      activation; used for test-time `detected` routing

Output:
    experiments/post_hoc_adaptation/v2/<ds>/{heads/<family>/head.pt, detector.pt, summary.json}

Usage:
    python run_per_family.py --dataset cifar10
    python run_per_family.py --dataset imagenet --severities 1,3,5

Note: this runner trains all 10 family heads sequentially (logistic regression
~1 min/head) + the detector (~2 min). Total wall time ~15-25 min/dataset.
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
from recovery.retrain.per_family import fit_per_family  # noqa: E402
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("cifar10", "imagenet"))
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    parser.add_argument(
        "--severities", default=None,
        help="Comma-separated training severities. Defaults to all config.severities.",
    )
    parser.add_argument(
        "--method", default=None,
        help="Override config.head_retrain.method.",
    )
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--cache_root", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    seed = int(cfg.get("seed", 42))
    set_all_seeds(seed)

    dataset = args.dataset
    device = cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"

    severities = (
        tuple(int(s) for s in args.severities.split(","))
        if args.severities is not None
        else tuple(int(s) for s in cfg["severities"])
    )
    corruptions = list(cfg["corruptions"])
    print(f"[s3v2] corruptions={corruptions}")
    print(f"[s3v2] severities={severities}")

    cache_root = _resolve_cache_root(cfg, args.cache_root)
    art_dir = CHECKPOINT_DIR / f"{dataset}_baseline"
    artifacts = load_cbm_artifacts(art_dir, device="cpu")

    method = args.method or cfg["head_retrain"]["method"]
    l2_reg = float(cfg["head_retrain"].get("l2_reg", 1.0e-4))
    sgd = cfg["head_retrain"].get("sgd", {})
    sgd_epochs = int(sgd.get("epochs", 10))
    sgd_lr = float(sgd.get("lr", 1.0e-4))
    sgd_batch_size = int(sgd.get("batch_size", 512))

    out_dir = Path(args.out_dir) if args.out_dir else (
        REPO_ROOT / "experiments" / "post_hoc_adaptation" / "v2" / dataset
    )

    t0 = time.time()
    summary = fit_per_family(
        dataset=dataset, artifacts=artifacts,
        cache_root=cache_root, out_dir=out_dir,
        corruptions=corruptions, severities=severities,
        method=method,
        detector_cfg=cfg.get("family_detector"),
        l2_reg=l2_reg,
        sgd_epochs=sgd_epochs, sgd_lr=sgd_lr, sgd_batch_size=sgd_batch_size,
        seed=seed, device=device,
    )
    print(f"[s3v2] done in {round(time.time() - t0, 1)}s — {out_dir}")
    print(f"[s3v2] detector best_val_acc={summary['detector']['best_val_acc']:.3f}")


if __name__ == "__main__":
    main()

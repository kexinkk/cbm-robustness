"""Phase 5 pair-generation runner — one (split, corruption, severity) cell per call.

For `--corruption clean`, skips severity and writes clean activations from the
upstream Phase-1 cache for the requested split (no fresh CLIP forward).

Cache target:
    <cache_root>/<ds>/<split>/clean/<image_id>.pt              # --corruption clean
    <cache_root>/<ds>/<split>/<corruption>_sev<s>/<image_id>.pt # otherwise

`--split` is `train` (head fit) or `val` (hyperparam selection / early stop).
Mirrors Phase-1 baseline's argmax-val sweep protocol.

Skip-if-exists restartable.

Usage:
    # Clean train (~5 GPU-min cifar / ~60 GPU-min imagenet across 3 chunks)
    python run_pair_gen.py --dataset cifar10 --split train --corruption clean
    python run_pair_gen.py --dataset imagenet --split train --corruption clean

    # Clean val (~1 GPU-min cifar / ~30 GPU-min imagenet)
    python run_pair_gen.py --dataset cifar10 --split val --corruption clean
    python run_pair_gen.py --dataset imagenet --split val --corruption clean

    # One corrupted cell (run via SLURM array — see scripts/slurm/post_hoc_adaptation/)
    python run_pair_gen.py --dataset cifar10 --split train --corruption gaussian_noise --severity 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from corruptions.corruption_eval import _clip_forward_factory, _load_clip  # noqa: E402
from datasets.paths import CHECKPOINT_DIR  # noqa: E402
from cbm.dcbm.persistence import load_cbm_artifacts  # noqa: E402
from recovery import pair_gen_cell, pair_gen_clean  # noqa: E402
from common.seeding import set_all_seeds  # noqa: E402


def _resolve_cache_root(cfg: dict, override: str | None) -> Path:
    if override:
        return Path(override)
    # Workspace symlink target — `experiments/post_hoc_adaptation/activations`
    # is gitignored and may be a symlink into a scratch workspace.
    rel = cfg["cache"]["root"]
    p = REPO_ROOT / rel
    p.mkdir(parents=True, exist_ok=True)
    return p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("cifar10", "imagenet"))
    parser.add_argument(
        "--split", required=True, choices=("train", "val"),
        help="Upstream split to pair-gen from. Train fits the head; val is for "
             "hyperparam selection / family-detector early stopping / "
             "severity-extrapolation sanity check.",
    )
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    parser.add_argument(
        "--corruption", required=True,
        help="Corruption name (one of 10 supported) OR 'clean' for the one-time clean pass.",
    )
    parser.add_argument(
        "--severity", type=int, default=None,
        help="Required for non-clean corruptions; must be in config.severities.",
    )
    parser.add_argument(
        "--cache_root", default=None,
        help="Override config.yaml cache.root. Defaults to "
             "experiments/post_hoc_adaptation/activations (workspace symlink).",
    )
    parser.add_argument(
        "--batch_size", type=int, default=None,
        help="Override default (1024 for clean, 128 for corrupted cell).",
    )
    parser.add_argument("--no_skip_existing", action="store_true",
                        help="Re-compute even when cache file exists.")
    parser.add_argument(
        "--bank_ckpt", default=None,
        help="Checkpoint dir name under CHECKPOINT_DIR (default <dataset>_baseline). "
             "Pair with a corrupt-bank --cache_root to regenerate activations in "
             "that bank's concept space (CLIP forward is bank-independent).",
    )
    parser.add_argument(
        "--shard_idx", type=int, default=0,
        help="SLURM array shard index (0-based). Default 0 = no sharding.",
    )
    parser.add_argument(
        "--n_shards", type=int, default=1,
        help="Total number of array shards. Items split contiguously; "
             "cell output dir is shared across shards (array-safe via "
             "skip_existing).",
    )
    args = parser.parse_args()
    if not (0 <= args.shard_idx < max(args.n_shards, 1)):
        parser.error(
            f"--shard_idx {args.shard_idx} out of range for --n_shards {args.n_shards}"
        )

    cfg = yaml.safe_load(open(args.config))
    seed = int(cfg.get("seed", 42))
    set_all_seeds(seed)

    device = cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise RuntimeError("GPU required for pair generation")

    dataset = args.dataset
    split = args.split
    per_ds = cfg["per_dataset"][dataset]
    n_per_class_key = f"{split}_n_per_class"
    if n_per_class_key not in per_ds:
        parser.error(
            f"config.per_dataset.{dataset}.{n_per_class_key} missing — "
            f"expected `train_n_per_class` and `val_n_per_class` keys."
        )
    n_per_class = int(per_ds[n_per_class_key])
    n_classes = per_ds.get("n_classes")

    cache_root = _resolve_cache_root(cfg, args.cache_root)
    print(f"[pair-gen] cache_root={cache_root}")

    art_dir = CHECKPOINT_DIR / (args.bank_ckpt or f"{dataset}_baseline")
    print(f"[pair-gen] bank_ckpt={art_dir.name}")
    artifacts = load_cbm_artifacts(art_dir, device=device)
    manifest = artifacts["manifest"]
    print(f"[pair-gen] artifacts K={manifest['n_clusters']} D={manifest['clip_dim']} "
          f"C={manifest['num_classes']}")

    t0 = time.time()
    if args.corruption == "clean":
        bs = args.batch_size or 1024
        result = pair_gen_clean(
            dataset=dataset, artifacts=artifacts,
            cache_root=cache_root,
            n_per_class=n_per_class, split=split, n_classes=n_classes,
            batch_size=bs, device=device, seed=seed,
            skip_existing=not args.no_skip_existing,
            shard_idx=args.shard_idx, n_shards=args.n_shards,
        )
    else:
        if args.severity is None:
            parser.error("--severity required for non-clean corruption")
        if args.severity not in cfg["severities"]:
            parser.error(
                f"--severity {args.severity} not in config.severities "
                f"({cfg['severities']})"
            )
        if args.corruption not in cfg["corruptions"]:
            parser.error(
                f"--corruption {args.corruption!r} not in config.corruptions "
                f"({cfg['corruptions']})"
            )
        bs = args.batch_size or 128
        clip_model, preprocess = _load_clip(device)
        clip_forward = _clip_forward_factory(clip_model, preprocess, device)
        result = pair_gen_cell(
            dataset=dataset, corruption=args.corruption, severity=args.severity,
            artifacts=artifacts, clip_forward=clip_forward,
            cache_root=cache_root,
            n_per_class=n_per_class, split=split, n_classes=n_classes,
            batch_size=bs, device=device, seed=seed,
            skip_existing=not args.no_skip_existing,
            shard_idx=args.shard_idx, n_shards=args.n_shards,
        )

    result["wall_seconds"] = round(time.time() - t0, 1)
    print(f"[pair-gen] result: {json.dumps(result, indent=2)}")


if __name__ == "__main__":
    main()

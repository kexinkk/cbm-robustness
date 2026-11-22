"""Phase 5 evaluation grid — score B0 + S3-V1/V2/V3 (+ CONDA + external #2)
on 100 cells × 2 DS using cached Phase-2 textspan_stability test subsets.

Step 8.

Usage:
    python run_eval_grid.py --dataset cifar10 --condition b0
    # condition ∈ supported: b0 / s3_v1 / s3_v3 / conda_csa / conda_lpa / conda_csa_lpa
    #            deferred:  s3_v2_oracle / s3_v2_detected / external_2

Output:
    experiments/post_hoc_adaptation/eval/<ds>/<condition>/grid.parquet
        — columns: corruption, severity, n, accuracy, top5_acc, loss_mean
    experiments/post_hoc_adaptation/eval/<ds>/<condition>/summary.json
        — run metadata: git SHA, condition, dataset, subset N, wall_seconds

Test subset is taken from `experiments/textspan_stability/config.yaml` so the
eval grid is comparable to the Phase-2 stability scalars (same n=1000 subset).
Corrupted-test CLIP-embedding cache is shared at
`data/post_hoc_adaptation/test_clip_emb/<ds>/<corruption>_sev<s>.pt`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from corruptions.corruption_eval import (  # noqa: E402
    _build_cifar10_corrupt_fn, _build_imagenet_corrupt_fn,
    _clip_forward_factory, _load_clip,
)
from datasets.paths import CHECKPOINT_DIR  # noqa: E402
from cbm.dcbm.persistence import load_cbm_artifacts  # noqa: E402
from recovery.eval_grid import (  # noqa: E402
    SUPPORTED_CONDITIONS, DEFERRED_CONDITIONS, CR_CONDITIONS,
    build_adapter, recovery_provenance, load_test_subset, rows_to_dicts, run_grid,
)
from common.seeding import set_all_seeds  # noqa: E402


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("cifar10", "imagenet"))
    parser.add_argument(
        "--condition", required=True,
        choices=list(SUPPORTED_CONDITIONS) + list(DEFERRED_CONDITIONS),
    )
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    parser.add_argument(
        "--textspan_config",
        default=str(REPO_ROOT / "experiments" / "textspan_stability" / "config.yaml"),
        help="Source of the test-subset stratification parameters (n_per_class / seed)."
    )
    parser.add_argument(
        "--cache_root", default=None,
        help="Override default test-emb cache path (data/post_hoc_adaptation/test_clip_emb).",
    )
    parser.add_argument(
        "--out_dir", default=None,
        help="Override default output dir (experiments/post_hoc_adaptation/eval/<ds>/<cond>).",
    )
    parser.add_argument(
        "--bank_ckpt", default=None,
        help="Checkpoint dir name under CHECKPOINT_DIR (default <dataset>_baseline). "
             "Use the corrupt-bank ckpt to score the recovery suite on an alternative bank.",
    )
    parser.add_argument(
        "--artifact_subdir", default="post_hoc_adaptation",
        help="experiments/ subdir holding the recovery artifacts for non-stock conditions "
             "(default post_hoc_adaptation). Set to post_hoc_adaptation_corrupted_bank for "
             "corrupt-bank-refit recovery weights.",
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--skip_clean", action="store_true",
        help="Skip the clean (severity=0) reference cell in the output grid.",
    )
    args = parser.parse_args()

    if args.condition in DEFERRED_CONDITIONS:
        raise SystemExit(
            f"condition {args.condition!r} is deferred — see "
            f"`PLAN_phase5_kickoff_0526.md` §5 Step 8 / eval_grid.SUPPORTED_CONDITIONS."
        )

    p5_cfg = yaml.safe_load(open(args.config))
    ts_cfg = yaml.safe_load(open(args.textspan_config))
    dataset = args.dataset
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("GPU required for eval-grid (CLIP forward on corrupted cells)")

    seed = int(ts_cfg.get("seed", 42))
    set_all_seeds(seed)

    ts_per_ds = ts_cfg["per_dataset"][dataset]
    n_per_class = int(ts_per_ds["n_per_class"])
    n_classes = ts_per_ds.get("n_classes")

    cache_root = Path(args.cache_root) if args.cache_root else (
        REPO_ROOT / "data" / "post_hoc_adaptation" / "test_clip_emb"
    )
    out_dir = Path(args.out_dir) if args.out_dir else (
        HERE / "eval" / dataset / args.condition
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[eval-grid] dataset={dataset} condition={args.condition} device={device}")
    print(f"[eval-grid] subset n_per_class={n_per_class} seed={seed}")
    print(f"[eval-grid] cache_root={cache_root}")
    print(f"[eval-grid] out_dir={out_dir}")

    # --- artifacts ---
    t0 = time.time()
    bank_ckpt = args.bank_ckpt or f"{dataset}_baseline"
    print(f"[eval-grid] bank_ckpt={bank_ckpt} artifact_subdir={args.artifact_subdir}")
    artifacts = load_cbm_artifacts(CHECKPOINT_DIR / bank_ckpt, device=device)
    subset = load_test_subset(
        dataset, artifacts,
        n_per_class=n_per_class, n_classes=n_classes, seed=seed, device=device,
    )
    print(f"[eval-grid] subset N={len(subset.image_ids)}")

    # --- adapter ---
    adapter = build_adapter(
        args.condition, artifacts, dataset=dataset,
        experiments_root=REPO_ROOT / "experiments", device=device,
        ph_subdir=args.artifact_subdir,
    )
    print(f"[eval-grid] adapter={adapter.name}")

    # --- corruption + CLIP pipeline ---
    clip_model, preprocess = _load_clip(device)
    clip_forward = _clip_forward_factory(clip_model, preprocess, device)
    corrupt_fn = (
        _build_cifar10_corrupt_fn(subset.class_names_by_id)
        if dataset == "cifar10" else
        _build_imagenet_corrupt_fn(subset.class_names_by_id)
    )

    # --- sweep ---
    corruptions = list(ts_cfg["corruptions"])
    severities = [int(s) for s in ts_cfg["severities"]]
    rows = run_grid(
        adapter, subset, dataset=dataset,
        corruptions=corruptions, severities=severities,
        clip_forward=clip_forward, corrupt_fn=corrupt_fn,
        cache_root=cache_root, include_clean=not args.skip_clean,
        batch_size=args.batch_size,
    )

    # --- write outputs ---
    df = pd.DataFrame(rows_to_dicts(rows))
    df.to_parquet(out_dir / "grid.parquet", index=False)

    wall = time.time() - t0
    summary = {
        "dataset": dataset,
        "condition": args.condition,
        "bank_ckpt": bank_ckpt,
        "artifact_subdir": args.artifact_subdir,
        "n_subset": len(subset.image_ids),
        "n_per_class": n_per_class,
        "seed": seed,
        "corruptions": corruptions,
        "severities": severities,
        "include_clean": not args.skip_clean,
        "n_cells_evaluated": len(rows),
        "wall_seconds": round(wall, 1),
        "git_sha": _git_sha(),
        "cache_root": str(cache_root),
    }
    if args.condition in CR_CONDITIONS:
        summary["recovery_provenance"] = recovery_provenance(
            REPO_ROOT / "experiments", dataset, ph_subdir=args.artifact_subdir)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[eval-grid] wrote {out_dir/'grid.parquet'} ({len(rows)} rows)")
    print(f"[eval-grid] wrote {out_dir/'summary.json'}")
    print(f"[eval-grid] wall = {wall:.1f}s")

    # Quick console summary
    if "clean" in df["corruption"].values:
        clean_acc = float(df[df["corruption"] == "clean"]["accuracy"].iloc[0])
        print(f"[eval-grid] clean accuracy = {clean_acc:.4f}")
    corr_df = df[df["corruption"] != "clean"]
    if not corr_df.empty:
        print(f"[eval-grid] corrupted accuracy mean = {corr_df['accuracy'].mean():.4f} "
              f"(min={corr_df['accuracy'].min():.4f} max={corr_df['accuracy'].max():.4f})")


if __name__ == "__main__":
    main()

"""Recompute the CLEAN cell of the eval grid under the adapted model.

Unified-recovery conditions (s2_v1 = CR-Unified, s2s3_v1 = CR+LPR-Unified)
historically reset to stock DCBM on the clean cell, so their reported clean
accuracy was stock's, not the adapted model's. With `adapt_clean=True`
(now the canonical default in eval_grid.build_adapter) the single unified
W_r / head is applied on clean too.

`adapt_clean` only changes the CLEAN cell — the 50 corrupted rows are
identical — so this script patches just the `clean` row of each condition's
existing grid.parquet. No retrain, no GPU: the clean embeddings are read
from the cached clean propagation; the forward is a matmul on CPU.

Usage:
    python recompute_clean_under_adaptation.py --dataset imagenet
    python recompute_clean_under_adaptation.py            # both datasets, both conds
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datasets.paths import CHECKPOINT_DIR  # noqa: E402
from cbm.dcbm.persistence import load_cbm_artifacts  # noqa: E402
from recovery.eval_grid import (  # noqa: E402
    build_adapter, eval_cell_logits, load_test_subset,
)
from common.seeding import set_all_seeds  # noqa: E402

UNIFIED_RECOVERY = ("s2_v1", "s2s3_v1")  # only these change on the clean cell


def recompute_clean(dataset: str, conditions: list[str], *, dry_run: bool) -> None:
    p5_cfg = yaml.safe_load(open(HERE / "config.yaml"))
    ts_cfg = yaml.safe_load(
        open(REPO_ROOT / "experiments" / "textspan_stability" / "config.yaml")
    )
    seed = int(ts_cfg.get("seed", 42))
    set_all_seeds(seed)
    ts_per_ds = ts_cfg["per_dataset"][dataset]
    n_per_class = int(ts_per_ds["n_per_class"])
    n_classes = ts_per_ds.get("n_classes")

    device = "cpu"
    artifacts = load_cbm_artifacts(CHECKPOINT_DIR / f"{dataset}_baseline", device=device)
    subset = load_test_subset(
        dataset, artifacts,
        n_per_class=n_per_class, n_classes=n_classes, seed=seed, device=device,
    )
    labels = subset.labels

    # Sanity: b0 clean must reproduce the parquet's stock clean (validates subset/seed).
    b0 = build_adapter("b0", artifacts, dataset=dataset,
                       experiments_root=REPO_ROOT / "experiments", device=device)
    b0.prepare_cell("clean", 0)
    b0_clean = eval_cell_logits(b0.forward(subset.clean_clip_emb), labels,
                                corruption="clean", severity=0).accuracy
    print(f"[{dataset}] b0 clean (recomputed) = {b0_clean:.4f}  "
          f"(should match stock clean in any grid.parquet)")

    for cond in conditions:
        out_dir = HERE / "eval" / dataset / cond
        pq = out_dir / "grid.parquet"
        if not pq.exists():
            print(f"[{dataset}/{cond}] no grid.parquet — skip")
            continue
        df = pd.read_parquet(pq)
        old = df.loc[df.corruption == "clean"]
        old_acc = float(old.accuracy.iloc[0]) if len(old) else float("nan")

        adapter = build_adapter(
            cond, artifacts, dataset=dataset,
            experiments_root=REPO_ROOT / "experiments", device=device,
            adapt_clean=True,
        )
        adapter.prepare_cell("clean", 0)
        m = eval_cell_logits(adapter.forward(subset.clean_clip_emb), labels,
                             corruption="clean", severity=0)
        print(f"[{dataset}/{cond}] clean: stock-fallback {old_acc:.4f} "
              f"-> adapted {m.accuracy:.4f}  (Δclean {(m.accuracy-old_acc)*100:+.2f} pp)")

        if dry_run:
            continue
        mask = df.corruption == "clean"
        if not mask.any():
            print(f"[{dataset}/{cond}] grid has no clean row — skip write")
            continue
        df.loc[mask, "accuracy"] = m.accuracy
        df.loc[mask, "top5_acc"] = m.top5_acc
        df.loc[mask, "loss_mean"] = m.loss_mean
        df.loc[mask, "n"] = m.n
        df.to_parquet(pq, index=False)
        print(f"[{dataset}/{cond}] patched clean row in {pq}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("cifar10", "imagenet"), default=None,
                    help="default: both")
    ap.add_argument("--conditions", default=",".join(UNIFIED_RECOVERY))
    ap.add_argument("--dry_run", action="store_true",
                    help="print old vs new clean acc, do not write parquet")
    args = ap.parse_args()
    datasets = [args.dataset] if args.dataset else ["cifar10", "imagenet"]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for ds in datasets:
        recompute_clean(ds, conditions, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

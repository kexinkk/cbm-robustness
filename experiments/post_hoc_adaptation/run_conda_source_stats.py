"""Phase 5 — CONDA source-stats: class-conditional Mahalanobis (μ, Σ) on
pre-softmax bank logits.

"Architectural deviations from upstream CONDA". CSA's Mahalanobis loss
lives in **pre-softmax** bank-logit space, not on post-softmax `a`.

Inputs:
    upstream clean train CLIP-emb cache (full split — not the pair-gen
    subsample, since CONDA uses the entire source training distribution
    for its Gaussian fit).

Estimator:
    cifar10:  EmpiricalCovariance per-class (K=215 < CLIP-512 → full-rank).
    imagenet: --pool_classes --pool_shrinkage 0.3. The bank-logit covariance is
              rank-≤512 (bank = 512→K lift), so at K=2048 a per-class fit is
              singular and LedoitWolf under-regularizes (cond# ~1e11) → CSA
              hurts −3.1pp. A pooled + isotropically-shrunk metric is
              well-conditioned (cond# ~3.8e3) → CSA recovers +6.1pp. Pooling
              without shrinkage does NOT fix the conditioning.

Output:
    experiments/post_hoc_adaptation/conda/<ds>/source_stats.pt
        — torch.save({"means": [(K,)] × C, "precisions": [(K,K)] × C,
                       "num_classes": C, "K": K, "estimator": str,
                       "n_per_class": [N₀, ..., N_{C-1}]})
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datasets.paths import CHECKPOINT_DIR  # noqa: E402
from cbm.dcbm.persistence import load_cbm_artifacts  # noqa: E402
from recovery.conda.mahalanobis import (  # noqa: E402
    SourceStats, sample_estimator, sample_estimator_pooled,
)
from recovery.conda.model import DCBMCondaShim  # noqa: E402
from recovery.pair_gen import _read_upstream_emb  # noqa: E402
from common.seeding import set_all_seeds  # noqa: E402


# cifar10 / imagenet → default estimator choice (see module docstring).
_DEFAULT_ESTIMATOR = {"cifar10": "empirical", "imagenet": "ledoit_wolf"}


def _compute_bank_logits(
    shim: DCBMCondaShim, clip_emb: torch.Tensor, *,
    batch_size: int = 4096, device: str,
) -> np.ndarray:
    """Pre-softmax bank logits (no proj) for (N, D) CLIP embeddings; CPU numpy."""
    shim.eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, clip_emb.shape[0], batch_size):
            chunk = clip_emb[s:s + batch_size].to(device)
            # bank_logits = clip_emb @ centroids.T / centroid_norms_sq  (proj=I).
            bl = shim.bank_logits(chunk)
            out.append(bl.cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("cifar10", "imagenet"))
    parser.add_argument(
        "--estimator", default=None, choices=("empirical", "ledoit_wolf"),
        help="Covariance estimator. Default: empirical (cifar) / ledoit_wolf (imagenet).",
    )
    parser.add_argument(
        "--pool_classes", action="store_true",
        help="Tied (pooled) within-class covariance — one shared precision across "
             "all classes instead of per-class. Fixes N_per_class ≪ K conditioning "
             "(imagenet K=2048). Default out path: source_stats_pooled.pt.",
    )
    parser.add_argument(
        "--pool_shrinkage", type=float, default=0.0,
        help="Isotropic shrinkage ∈ [0,1] for pooled covariance (0 = pure MLE). "
             "Only used with --pool_classes.",
    )
    parser.add_argument(
        "--bank_ckpt", default=None,
        help="Checkpoint dir name under CHECKPOINT_DIR (default <dataset>_baseline). "
             "Use the corrupt-bank ckpt to fit source-stats in its concept space.",
    )
    parser.add_argument("--split", default="train", choices=("train", "val", "test"))
    parser.add_argument(
        "--out_path", default=None,
        help="Override default output path "
             "(`experiments/post_hoc_adaptation/conda/<ds>/source_stats.pt`).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=4096)
    args = parser.parse_args()

    set_all_seeds(args.seed)
    dataset = args.dataset
    device = "cuda" if torch.cuda.is_available() else "cpu"
    estimator = args.estimator or _DEFAULT_ESTIMATOR[dataset]

    # --- artifacts + shim (proj=I) ---
    art_dir = CHECKPOINT_DIR / (args.bank_ckpt or f"{dataset}_baseline")
    print(f"[conda-stats] bank_ckpt={art_dir.name}")
    artifacts = load_cbm_artifacts(art_dir, device=device)
    shim = DCBMCondaShim.from_artifacts(artifacts, device=device)
    K = shim.K
    C = shim.C
    print(f"[conda-stats] {dataset}: K={K} C={C} estimator={estimator} device={device}")

    # --- upstream clean train CLIP cache + class-index labels ---
    image_ids, embs, class_names = _read_upstream_emb(dataset, args.split)
    sorted_classes = sorted(set(class_names))
    if len(sorted_classes) != C:
        raise ValueError(
            f"class count mismatch: upstream {len(sorted_classes)} vs manifest {C}"
        )
    cls_to_idx = {c: i for i, c in enumerate(sorted_classes)}
    labels = np.array([cls_to_idx[c] for c in class_names], dtype=np.int64)
    print(f"[conda-stats] N={embs.shape[0]} D={embs.shape[1]} "
          f"min_per_class={int(np.bincount(labels).min())} "
          f"max_per_class={int(np.bincount(labels).max())}")
    if int(np.bincount(labels).min()) < 2:
        raise RuntimeError(
            "covariance fit needs ≥2 samples per class; upstream cache underpopulated"
        )

    # --- pre-softmax bank logits ---
    t0 = time.time()
    bank_logits = _compute_bank_logits(
        shim, embs, batch_size=args.batch_size, device=device,
    )
    print(f"[conda-stats] bank_logits {bank_logits.shape} dtype={bank_logits.dtype} "
          f"computed in {time.time() - t0:.1f}s")

    # --- (pooled or per-class) Gaussian fit ---
    t1 = time.time()
    if args.pool_classes:
        stats, pool_info = sample_estimator_pooled(
            bank_logits, labels, num_classes=C, shrinkage=args.pool_shrinkage,
        )
        print(f"[conda-stats] sample_estimator_pooled wall = {time.time() - t1:.1f}s "
              f"(N_pooled={pool_info['n_total']} ≫ K={K})")
        cond_med = cond_max = pool_info["cond"]  # one shared precision
        print(f"[conda-stats] pooled precision cond#={cond_med:.2e} "
              f"shrinkage={pool_info['shrinkage']}")
        if not np.isfinite(cond_max):
            raise RuntimeError("pooled precision is singular — raise --pool_shrinkage")
    else:
        stats = sample_estimator(bank_logits, labels, num_classes=C, estimator=estimator)
        print(f"[conda-stats] sample_estimator wall = {time.time() - t1:.1f}s")

        # --- precision sanity (condition number / NaN check) ---
        # Sample classes if C is large — np.linalg.cond is SVD-bound (O(K^3))
        # which costs ~8s per 2048×2048 matrix on CPU, untenable at C=1000.
        rng = np.random.default_rng(args.seed)
        sample_size = min(16, C)
        sampled = rng.choice(C, size=sample_size, replace=False) if C > sample_size else np.arange(C)
        cond_numbers = []
        for k in sampled:
            try:
                cond_numbers.append(float(np.linalg.cond(stats.precisions[int(k)])))
            except np.linalg.LinAlgError:
                cond_numbers.append(float("inf"))
        cond_max = max(cond_numbers)
        cond_med = float(np.median(cond_numbers))
        print(f"[conda-stats] precision cond# ({len(sampled)}/{C} sampled): "
              f"median={cond_med:.2e} max={cond_max:.2e}")
        if not np.isfinite(cond_max):
            raise RuntimeError("at least one class precision is singular — try ledoit_wolf")

    # --- save ---
    # Pooled mode stores ONE shared precision (stats.precisions are all the same
    # object) — saving the C-length list would write 1000 identical 2048×2048
    # copies (~16 GB). run_conda.py broadcasts the single matrix back to C refs.
    default_name = "source_stats_pooled.pt" if args.pool_classes else "source_stats.pt"
    out_path = Path(args.out_path) if args.out_path else (
        REPO_ROOT / "experiments" / "post_hoc_adaptation" /
        "conda" / dataset / default_name
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    precisions_to_save = (
        [torch.from_numpy(stats.precisions[0])] if args.pool_classes
        else [torch.from_numpy(p) for p in stats.precisions]
    )
    payload = {
        "means": [torch.from_numpy(m) for m in stats.means],
        "precisions": precisions_to_save,
        "pooled": bool(args.pool_classes),
        "pool_shrinkage": float(args.pool_shrinkage) if args.pool_classes else None,
        "num_classes": int(C),
        "K": int(K),
        "estimator": "pooled" if args.pool_classes else estimator,
        "dataset": dataset,
        "split": args.split,
        "n_per_class": np.bincount(labels).tolist(),
        "precision_cond_median": cond_med,
        "precision_cond_max": cond_max,
        "seed": args.seed,
    }
    torch.save(payload, out_path)
    summary = {k: v for k, v in payload.items() if k not in ("means", "precisions")}
    print(f"[conda-stats] saved → {out_path}")
    print(f"[conda-stats] summary: {json.dumps(summary, default=str)[:200]} ...")


if __name__ == "__main__":
    main()

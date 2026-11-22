"""Phase 5 S3-V3 — stability-aware single-gate column reweight.

Closed-form, no training. Takes the S3-V1 trained head and reweights each
column by the per-concept stability `s_k` from the Phase-4-prime leaderboard.

+ §2.4.

Math:

    W ∈ R^{C × K} is the trained linear head (V1's, after retrain on
    pooled clean + corrupted activations).
    s_k ∈ R^K is the per-concept stability vector — `global_sk` from
    `experiments/per_concept_leaderboard/<ds>/leaderboard.json`.

    W_V3 = W · diag(s)           # column reweight; "stable" concepts kept,
                                  # "unstable" concepts down-weighted

    Optional row renormalisation (preserve clean accuracy):
        ‖row_c(W_V3)‖₂ = ‖row_c(W)‖₂  ∀ c

Sparse-`s_k` handling: the leaderboard only contains centroids that pass the
`min_appearances=100` filter (cifar: 142/215 concepts; imagenet: 1191/2048).
Concepts NOT in the leaderboard default to `s_k = 1.0` (no reweight) on the
basis that "never-in-top-K" concepts have minimal contribution anyway.

V3 architecture: one global s_k (rank agreement cifar 0.83 / imagenet
0.88, both HIGH) — single global `s_k`, not per-family `s_k^f`.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from cbm.dcbm.persistence import LinearProbe


def load_global_sk(
    leaderboard_path: Path,
    *,
    K: int,
    default: float = 1.0,
    aggregator: str = "mean",
) -> tuple[torch.Tensor, dict]:
    """Read `global_sk` from leaderboard.json and broadcast to a full K-vector.

    `global_sk` is stored as `{centroid_idx_str: {mean, median, n_appearances}}`
    for concepts that pass the min_appearances filter; missing concepts default
    to `default` (= 1.0, i.e. no reweight).

    Args:
      aggregator: which scalar to pull from each per-concept entry. Default
        "mean" (mean cosine across all corruptions × severities per the
        global_sk computation of the per-concept leaderboard).
        "median" available as an ablation.

    Returns:
      s: Tensor (K,) — stability values, default-filled
      meta: dict — coverage stats + leaderboard metadata
    """
    with open(leaderboard_path) as f:
        leaderboard = json.load(f)
    if "global_sk" not in leaderboard:
        raise KeyError(
            f"'global_sk' missing in {leaderboard_path}. "
            "Phase-4-prime leaderboard JSON expected."
        )
    sk_map = leaderboard["global_sk"]
    s = torch.full((K,), float(default), dtype=torch.float32)
    n_set = 0
    for k_str, entry in sk_map.items():
        k = int(k_str)
        if 0 <= k < K:
            # entry is {mean, median, n_appearances}; pick aggregator scalar.
            if aggregator not in entry:
                raise KeyError(
                    f"aggregator {aggregator!r} missing from entry "
                    f"(have: {list(entry)}) for concept {k}"
                )
            s[k] = float(entry[aggregator])
            n_set += 1
    meta = {
        "leaderboard_path": str(leaderboard_path),
        "K": K,
        "aggregator": aggregator,
        "n_sk_set": n_set,
        "n_sk_default": K - n_set,
        "default": default,
        "sk_min": float(s.min().item()),
        "sk_max": float(s.max().item()),
        "sk_mean": float(s.mean().item()),
        "min_appearances_filter": leaderboard.get("min_appearances_filter"),
    }
    return s, meta


def reweight_head(
    v1_head_state: dict,
    s: torch.Tensor,
    *,
    renorm_rows: bool = True,
) -> tuple[LinearProbe, dict]:
    """Apply column reweight to the V1 head; optionally renormalise rows.

    Args:
      v1_head_state: torch state_dict with keys "linear.weight" and "linear.bias"
      s: (K,) stability vector
      renorm_rows: if True, rescale each row of W_V3 to preserve the row L2 norm
        from the V1 head. Compensates for any logit-magnitude shift that the
        column-reweight introduces, keeping clean-accuracy ~ stable.

    Returns:
      head: LinearProbe with reweighted (and optionally renorm'd) weights
      summary: dict with row-norm-shift statistics
    """
    W = v1_head_state["linear.weight"].clone()   # (C, K)
    b = v1_head_state["linear.bias"].clone()     # (C,)
    C, K = W.shape
    if s.shape != (K,):
        raise ValueError(f"s shape {tuple(s.shape)} ≠ ({K},)")

    W_v3 = W * s.view(1, K)                       # broadcast: column reweight
    row_norm_v1 = W.norm(dim=1)                   # (C,)
    row_norm_v3 = W_v3.norm(dim=1)
    row_shift = (row_norm_v3 - row_norm_v1).abs()

    if renorm_rows:
        scale = (row_norm_v1 / (row_norm_v3 + 1e-12)).view(C, 1)
        W_v3 = W_v3 * scale

    head = LinearProbe(input_dim=K, num_classes=C)
    with torch.no_grad():
        head.linear.weight.copy_(W_v3)
        head.linear.bias.copy_(b)  # bias unchanged; reweight acts on K-axis only

    summary = {
        "C": int(C),
        "K": int(K),
        "renorm_rows": renorm_rows,
        "row_norm_v1_mean": float(row_norm_v1.mean().item()),
        "row_norm_v3_pre_renorm_mean": float(row_norm_v3.mean().item()),
        "row_norm_shift_mean": float(row_shift.mean().item()),
        "row_norm_shift_max": float(row_shift.max().item()),
    }
    return head, summary


def apply_reweight(
    dataset: str,
    *,
    v1_head_path: Path,
    leaderboard_path: Path,
    out_dir: Path,
    renorm_rows: bool = True,
    artifacts: dict | None = None,
) -> dict:
    """Build the S3-V3 head: load V1 + reweight by global_sk; save + return summary.

    `artifacts` is optional — only used to look up K from the manifest for the
    `default=1.0` broadcast. If not provided, K is inferred from the V1 head
    shape.

    Output:
      <out_dir>/head.pt        — torch.save(head.state_dict())
      <out_dir>/summary.json   — reweight metadata + sanity stats
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    v1_state = torch.load(v1_head_path, map_location="cpu", weights_only=False)
    K = int(v1_state["linear.weight"].shape[1])
    s, sk_meta = load_global_sk(leaderboard_path, K=K)
    head, reweight_summary = reweight_head(v1_state, s, renorm_rows=renorm_rows)

    torch.save(head.state_dict(), out_dir / "head.pt")
    summary = {
        "dataset": dataset,
        "v1_head_path": str(v1_head_path),
        "sk_meta": sk_meta,
        "reweight": reweight_summary,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[s3v3] {dataset}: s_k coverage {sk_meta['n_sk_set']}/{K} "
          f"(min={sk_meta['sk_min']:.3f} mean={sk_meta['sk_mean']:.3f} "
          f"max={sk_meta['sk_max']:.3f})")
    print(f"[s3v3] row_norm_shift mean={reweight_summary['row_norm_shift_mean']:.4f} "
          f"max={reweight_summary['row_norm_shift_max']:.4f} "
          f"(renorm_rows={renorm_rows})")
    print(f"[s3v3] saved → {out_dir}")
    return summary

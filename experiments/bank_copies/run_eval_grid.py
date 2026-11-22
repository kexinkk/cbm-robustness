"""J3 — score a CAB condition over the 51-cell grid (clean + 10×5), one seed.

Reuses the phase-5 eval-grid infra: `load_test_subset` (textspan seed-42 subset,
FIXED across seeds) + `run_grid` over the CACHED test cell embeddings (no CLIP
forward, no corruption — all 50 cells precomputed under
data/post_hoc_adaptation/test_clip_emb/imagenet).

Conditions:
  b0             stock DCBM (frozen C0)                    — harness-local baseline
  cab_max        per-concept max-pool, frozen scaler/head
  cab_select     per-image bank selection, frozen scaler/head (+ routing.json)
  cab_oracle     2-member {clean, true-family} max-pool
  cab_max_refit  cab_max with re-fit scaler/head (needs refit_pooled first)
  b0_refit       C0 with re-fit scaler/head (recipe control)

Usage:  python run_eval_grid.py --condition cab_max --seed 0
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

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import exp_common as C  # noqa: E402
import ablations as A  # noqa: E402  (frozen-head cab_* arms; demoted — see ablations.py)
from recovery.eval_grid import (  # noqa: E402
    StockDCBMAdapter, load_test_subset, rows_to_dicts, run_grid,
)
from common.seeding import set_all_seeds  # noqa: E402

CONDITIONS = ("b0", "cab_max", "cab_select", "cab_oracle", "cab_max_refit", "b0_refit",
              "cab_gate", "cab_rank", "cab_pool")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _load_banks(cfg: dict, seed: int, all_sev: bool):
    """(copy_banks, keys). Legacy: {family: bank} at the scalar `severity`.
    all_sev: the Setting-1 pool, {f"{family}_sev{S}": bank} over `bank_severities`
    (10 fam x 5 sev = 50 copies + C0 pooled in by the adapter)."""
    if not all_sev:
        return C.load_copy_banks(cfg, seed, device="cpu"), list(cfg["families"])
    ms = C.load_copy_banks_multisev(cfg, seed, device="cpu")
    banks = {f"{f}_sev{s}": b for (f, s), b in ms.items()}
    return banks, list(banks.keys())


def _build_adapter(condition: str, cfg: dict, seed: int, frozen_art: dict,
                   C0: torch.Tensor, device: str, *, mode: str = "max", beta: float = 0.25,
                   pool: str = "mean", metric: str = "dotnorm", topk_k: int = 2, tau: float = 0.1,
                   all_sev: bool = False):
    if all_sev and condition in ("b0", "b0_refit", "cab_max_refit"):
        raise SystemExit(f"--all-severities has no meaning for {condition} "
                         "(no 51-pool refit artifacts; use oracle_refit.py --phase setting1)")
    if condition == "b0":
        return StockDCBMAdapter(frozen_art, device=device)
    if condition == "cab_gate":
        banks, fams = _load_banks(cfg, seed, all_sev)
        return A.CABGateAdapter(frozen_art, C0, banks, fams, beta=beta, mode=mode,
                                top_m=int(cfg["select_topm"]), device=device)
    if condition == "cab_rank":
        banks, fams = _load_banks(cfg, seed, all_sev)
        return A.CABRankAdapter(frozen_art, C0, banks, fams, mode=mode,
                                top_m=int(cfg["select_topm"]), device=device)
    if condition == "cab_pool":
        banks, fams = _load_banks(cfg, seed, all_sev)
        return A.CABPoolAdapter(frozen_art, C0, banks, fams, pool=pool, metric=metric,
                                topk_k=topk_k, tau=tau, device=device)
    if condition == "b0_refit":
        art = C.load_refit_artifacts(cfg, "b0_refit", seed, C0, device=device)
        return StockDCBMAdapter(art, device=device)
    banks, fams = _load_banks(cfg, seed, all_sev)
    if condition == "cab_max":
        return A.CABMaxAdapter(frozen_art, C0, banks, fams, device=device, metric=metric)
    if condition == "cab_max_refit":
        art = C.load_refit_artifacts(cfg, "cab_max_refit", seed, C0, device=device)
        return A.CABMaxAdapter(art, C0, banks, fams, device=device)
    if condition == "cab_select":
        return A.CABSelectAdapter(frozen_art, C0, banks, fams,
                                  top_m=int(cfg["select_topm"]), device=device)
    if condition == "cab_oracle":
        return A.CABOracleAdapter(frozen_art, C0, banks, fams, device=device, metric=metric)
    raise ValueError(f"unknown condition {condition!r}; expected {CONDITIONS}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mode", default="max", choices=("max", "select", "oracle"),
                    help="cab_gate only: how the copy term is formed.")
    ap.add_argument("--beta", type=float, default=0.25,
                    help="cab_gate only: clean-base gate strength (0=b0, 1=old pooled arm).")
    ap.add_argument("--pool", default="mean", choices=("max", "mean", "topk", "softmax"),
                    help="cab_pool only: value-fed pooling operator (doc §3.3).")
    ap.add_argument("--metric", default="dotnorm", choices=("dotnorm", "cosine", "dotnorm_clean"),
                    help="cab_pool/cab_rank/cab_max/cab_oracle: projection metric (cosine = doc "
                         "a_j=cos(z,c); dotnorm_clean = z.B[k]/||C0[k]||^2, clean-norm denominator).")
    ap.add_argument("--topk_k", type=int, default=2, help="cab_pool topk: k.")
    ap.add_argument("--tau", type=float, default=0.1, help="cab_pool softmax: temperature.")
    ap.add_argument("--force", action="store_true", help="redo even if summary.json exists.")
    ap.add_argument("--all-severities", action="store_true",
                    help="pool = clean + 10 fam x 5 sev copies (Setting-1 pool, 51 banks) "
                         "instead of clean + 10 sev-3 copies; output dir gets suffix _sev15.")
    args = ap.parse_args()
    cfg = C.load_cfg()
    dataset = cfg["dataset"]
    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("GPU required for eval-grid")
    set_all_seeds(cfg["subset_seed"])   # subset draw is seed-42 fixed (plan §3)

    frozen_art = C.frozen_artifacts(cfg, device=device)
    C0 = frozen_art["centroids"].float()
    subset = load_test_subset(
        dataset, frozen_art, seed=cfg["subset_seed"], device=device,
        **{k: cfg["test_subset"][k] for k in ("n_per_class", "n_classes")},
    )
    print(f"[eval] condition={args.condition} seed={args.seed} subset N={len(subset.image_ids)}")

    adapter = _build_adapter(args.condition, cfg, args.seed, frozen_art, C0, device,
                             mode=args.mode, beta=args.beta, pool=args.pool,
                             metric=args.metric, topk_k=args.topk_k, tau=args.tau,
                             all_sev=args.all_severities)
    cond_tag = (adapter.name if args.condition in ("cab_gate", "cab_rank", "cab_pool")
                else args.condition)
    if args.condition in ("cab_max", "cab_oracle") and args.metric != "dotnorm":
        cond_tag += f"_{args.metric}"
    if args.all_severities:
        cond_tag += "_sev15"
    cache_root = REPO_ROOT / cfg["cell_cache"]
    severities = [int(s) for s in cfg["severities"]]
    if (C.eval_dir(cond_tag, args.seed) / "summary.json").exists() and not args.force:
        print(f"[eval] exists, skipping (use --force to redo): {C.eval_dir(cond_tag, args.seed)}")
        return 0

    t0 = time.time()
    rows = run_grid(
        adapter, subset, dataset=dataset,
        corruptions=list(cfg["families"]), severities=severities,
        clip_forward=None, corrupt_fn=None,     # cache-only (all cells precomputed)
        cache_root=cache_root, include_clean=True, batch_size=int(cfg["batch_size"]),
    )
    wall = time.time() - t0

    out_dir = C.eval_dir(cond_tag, args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows_to_dicts(rows))
    df.to_parquet(out_dir / "grid.parquet", index=False)

    clean_acc = float(df[df["corruption"] == "clean"]["accuracy"].iloc[0]) if "clean" in df["corruption"].values else float("nan")
    corr_df = df[df["corruption"] != "clean"]
    mean_corr = float(corr_df["accuracy"].mean()) if not corr_df.empty else float("nan")
    summary = {
        "condition": cond_tag, "seed": args.seed, "dataset": dataset,
        "mode": args.mode, "beta": args.beta, "all_severities": bool(args.all_severities),
        "metric": args.metric,
        "subset_seed": cfg["subset_seed"], "n_subset": len(subset.image_ids),
        "clean_acc": clean_acc, "mean_corr": mean_corr,
        "n_cells": len(rows), "wall_seconds": round(wall, 1),
        "git_sha": _git_sha(),
    }
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)

    if args.condition == "cab_select" and getattr(adapter, "routing", None):
        json.dump(adapter.routing, open(out_dir / "routing.json", "w"), indent=1)

    print(f"[eval] clean={clean_acc:.4f} mean_corr={mean_corr:.4f} "
          f"({wall:.0f}s) → {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

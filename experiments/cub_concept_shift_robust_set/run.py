#!/usr/bin/env python
"""CUB-200 DCBM RQ2 — per-concept shift d_k + capacity-matched prune-vs-random (CPU-only).

The CUB column of gap G3, DCBM family. Mirrors
`experiments/imagenet_concept_shift_robust_set/{run.py,ablation_capacity_matched.py}`
but folded into one runner, because CUB is small enough that the d_k pass and the
ablation fit in a single short-partition job.

d_k definition (author-confirmed 2026-09-20) — PLAIN d_k, no hold-out:

    raw_k(z) = z . C_k^T / ||C_k||^2                 (pre-softmax concept score)
    d_k = mean over 10 corruption types x 5 severities (50 cells)
          of mean_x |raw_k(corrupt) - raw_k(clean)|

`d_k_hold3` (severity 3 excluded) is emitted for the record but is NOT the primary
ranking; rho(d_k, d_k_hold3) ~ 0.999 on every other dataset/bank.

Inputs (all cached — no GPU/CLIP/SAM2 work here):
  bank        data/checkpoints/cub_baseline/{centroids,linear_head,scaler}      K=1024
  clean test  $DCBM_REPO/data/Embeddings/images_CUB_test_CLIP-ViT-B16.torch     N=5794
  refit pool  $DCBM_REPO/data/Embeddings/images_CUB_train_CLIP-ViT-B16.torch    N=5394
  corrupt z   experiments/cub_lfcbm_genericity/corrupted_test/<fam>_s<sev>.pt   50 cells
              (backbone-only CLIP z, so DCBM legitimately shares the LF-CBM cache;
               cub_c_propagation per-image dumps carry no clip_emb)
  geometry    $DCBM_REPO/data/Segments/stats/CUB_200_2011_SAM2_STATS_shard{0..3}of4.torch

REFIT PROTOCOL — fit on TRAIN, never val. CUB val is 600 images for 200 classes
(3/class), far too small to fit a K-dim 200-way head; fitting there collapses clean
accuracy to ~0.42 against a deployed 0.7575. Eval is the untouched full test (5794).

Arms (5 rankings + native baseline), all at identical dimension K so the contrast is
selection and not capacity:
  A_native          KMeans(K) built natively on the CUB crop pool (36,276 crops)
  B_prune_dk        keep K lowest d_k                                 <- primary
  B_prune_rand0/1/2 size-matched random subsets                       <- selection null
  B_prune_geom      keep K largest medoid min_side (crop-geometry control)
  B_prune_dkres_geom d_k residualized on log2(min_side)

Resumable: every (arm, K, seed) fit is appended to capacity_matched/results.jsonl and
skipped on re-submit; native KMeans banks are cached. Honors TIME_BUDGET_S.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from datasets.paths import CHECKPOINT_DIR, REPO_ROOT
from cbm.dcbm.persistence import load_cbm_artifacts
from cbm.dcbm.bank import (
    stack_segcrop_emb, centroids_from_segcrop, bank_crop_keys,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CHECKPOINT = "cub_baseline"
DCBM_REPO = Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM"))
DCBM_EMB = DCBM_REPO / "data/Embeddings"
TEST_EMB_FILE = DCBM_EMB / "images_CUB_test_CLIP-ViT-B16.torch"
TRAIN_EMB_FILE = DCBM_EMB / "images_CUB_train_CLIP-ViT-B16.torch"
CROP_BLOB = DCBM_REPO / "data/Segments/segcrop_CUB_200_2011_SAM2_CLIP-ViT-B16.torch"
STATS_GLOB = "CUB_200_2011_SAM2_STATS_shard*of4.torch"
CELL_ROOT = REPO / "experiments/cub_lfcbm_genericity/corrupted_test"

FAMILIES = ["fog", "gaussian_noise", "motion_blur", "patch_masking", "salt_and_pepper",
            "jpeg_compression", "row_column_dropout", "random_pixel_dropout",
            "sparse_random_occlusion", "structured_pixel_dropout"]
SEVERITIES = [1, 2, 3, 4, 5]
SEV = 3

SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",") if s.strip()]
MAX_ITER = int(os.environ.get("MAX_ITER", "2000"))
N_INIT = int(os.environ.get("N_INIT", "3"))
RANK_BY = [s for s in os.environ.get(
    "RANK_BY", "dk,rand0,rand1,rand2,geom,dkres_geom").split(",") if s]
INCLUDE_NATIVE = os.environ.get("INCLUDE_NATIVE", "1") == "1"
# CUB refit pool = train (5394). Stratified per seed so the 3 seeds carry fit variance;
# 5200 = 26/class. FIT_N=0 uses the full 5394 pool (no per-seed variance on prune arms).
FIT_N = int(os.environ.get("FIT_N", "5200"))
FIT_SPLIT = os.environ.get("FIT_SPLIT", "train")
_sz = os.environ.get("SIZES", "64,128,256,384,512,640,768,K")
_T0 = time.time()
TIME_BUDGET_S = int(os.environ.get("TIME_BUDGET_S", "0"))


def _time_left() -> float:
    return 1e9 if not TIME_BUDGET_S else TIME_BUDGET_S - (time.time() - _T0)


def _load_split(path: Path, class_to_idx=None):
    """-> (ids, emb (N,512), labels (N,), class_to_idx). Labels = sorted(class_name) index."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    ids = list(blob)
    emb = torch.stack([blob[k][0].float() for k in ids])
    cls = [blob[k][1] for k in ids]
    if class_to_idx is None:
        class_to_idx = {c: i for i, c in enumerate(sorted(set(cls)))}
    y = np.array([class_to_idx[c] for c in cls], dtype=np.int64)
    del blob
    return ids, emb, y, class_to_idx


def _medoid_min_side(C: torch.Tensor) -> np.ndarray:
    """min(w,h) of the SAM2 bbox behind each frozen-bank row (medoid => one crop each)."""
    cache = HERE / "geom_frozen.npz"
    if cache.exists():
        return np.load(cache, allow_pickle=True)["min_side"]
    blob = torch.load(CROP_BLOB, map_location="cpu", weights_only=False)
    keys = bank_crop_keys(blob, C)
    del blob
    stats: dict = {}
    for f in sorted((DCBM_REPO / "data/Segments/stats").glob(STATS_GLOB)):
        stats.update(torch.load(f, map_location="cpu", weights_only=False))
    pat = re.compile(r"^(.*)_OUT_CROP_(\d+)_X_\.jpg$")
    ms = []
    for k in keys:
        m = pat.match(k)
        seg = None
        if m:
            s = stats.get(m.group(1))
            i = int(m.group(2))
            if s and i < len(s["segments"]):
                seg = s["segments"][i]
        ms.append(min(seg[2], seg[3]) if seg else np.nan)
    ms = np.asarray(ms, dtype=np.float64)
    np.savez(cache, min_side=ms, crop_keys=np.array(keys, dtype=object))
    print(f"[geom] medoid min_side: med={np.nanmedian(ms):.0f}px "
          f"[{np.nanmin(ms):.0f}, {np.nanmax(ms):.0f}], "
          f"{int((~np.isfinite(ms)).sum())} unresolved", flush=True)
    return ms


def compute_dk(C: torch.Tensor, test_ids, TEST_EMB) -> tuple[np.ndarray, np.ndarray]:
    """Streaming d_k pass over all 50 cells. -> (dk, dk_hold3), both (K,)."""
    grids = HERE / "shift_grids.npz"
    if grids.exists():
        z = np.load(grids, allow_pickle=True)
        g = z["dk_grid"]
        keep = [i for i, s in enumerate(z["severities"]) if int(s) != SEV]
        print(f"[dk] reusing {grids.name}")
        return np.nanmean(g, axis=(1, 2)), np.nanmean(g[:, :, keep], axis=(1, 2))

    K = C.shape[0]
    NORMSQ = (C ** 2).sum(1)
    pos = {i: k for k, i in enumerate(test_ids)}
    CLEAN_RAW = (TEST_EMB @ C.t()) / NORMSQ
    dk_grid = np.full((K, len(FAMILIES), len(SEVERITIES)), np.nan, dtype=np.float64)

    for fi, fam in enumerate(FAMILIES):
        for si, sev in enumerate(SEVERITIES):
            p = CELL_ROOT / f"{fam}_s{sev}.pt"
            if not p.exists():
                print(f"  [dk] MISSING {p.name}"); continue
            cell = torch.load(p, map_location="cpu")
            cids = list(cell["image_ids"])
            idx = torch.tensor([pos[i] for i in cids], dtype=torch.long)
            cr = (cell["clip_emb"].float() @ C.t()) / NORMSQ
            dk_grid[:, fi, si] = (cr - CLEAN_RAW.index_select(0, idx)).abs().mean(0).numpy()
            del cell, cr
        print(f"[dk] done {fam}", flush=True)

    assert np.isfinite(dk_grid).all(), "d_k grid incomplete — a cell is missing"
    dk = np.nanmean(dk_grid, axis=(1, 2))
    keep = [i for i, s in enumerate(SEVERITIES) if s != SEV]
    dk_h3 = np.nanmean(dk_grid[:, :, keep], axis=(1, 2))
    np.savez_compressed(grids, dk_grid=dk_grid,
                        families=np.array(FAMILIES), severities=np.array(SEVERITIES))
    from scipy.stats import spearmanr
    print(f"[dk] K={K} mean={dk.mean():.5f} p90/p10="
          f"{np.percentile(dk,90)/np.percentile(dk,10):.3f} "
          f"rho(dk,hold3)={spearmanr(dk, dk_h3).statistic:.5f}", flush=True)
    return dk, dk_h3


def main() -> None:
    torch.set_grad_enabled(False)
    out_cache = HERE / "capacity_matched"
    out_cache.mkdir(parents=True, exist_ok=True)

    art = load_cbm_artifacts(CHECKPOINT_DIR / CHECKPOINT)
    C = art["centroids"].float()
    K, D = C.shape
    W = art["linear_head"].linear.weight.detach().float()
    n_classes = W.shape[0]

    test_ids, TEST_EMB, TEST_LAB, c2i = _load_split(TEST_EMB_FILE)
    _, FIT_EMB, FIT_LAB, _ = _load_split(TRAIN_EMB_FILE, c2i)
    print(f"K={K} D={D} classes={n_classes} test={len(test_ids)} "
          f"fit_pool={FIT_EMB.shape[0]} ({FIT_SPLIT})", flush=True)

    if FIT_EMB.shape[0] < FIT_N:
        print(f"[WARN] refit pool is short: {FIT_SPLIT} split has {FIT_EMB.shape[0]} "
              f"images but FIT_N={FIT_N} requested -> fitting on {FIT_EMB.shape[0]}. "
              f"Heads will be undertrained and prune-vs-random margins distorted.",
              flush=True)
    FIT_N_EFF = min(FIT_N, FIT_EMB.shape[0]) if FIT_N else FIT_EMB.shape[0]

    dk, dk_h3 = compute_dk(C, test_ids, TEST_EMB)

    # --- rankings (most robust first) ---------------------------------------
    ms = _medoid_min_side(C) if any(r in RANK_BY for r in ("geom", "dkres_geom")) else None
    ranks: dict[str, np.ndarray] = {}
    for name in RANK_BY:
        if name.startswith("rand"):
            ranks[name] = np.random.default_rng(int(name.removeprefix("rand"))).permutation(K)
        elif name == "dk":
            ranks[name] = np.argsort(dk)
        elif name == "dk_hold3":
            ranks[name] = np.argsort(dk_h3)
        elif name == "geom":
            ranks[name] = np.argsort(-np.where(np.isfinite(ms), ms, -np.inf), kind="stable")
        elif name == "dkres_geom":
            from scipy.stats import spearmanr
            ls = np.log2(np.where(np.isfinite(ms) & (ms > 0), ms, np.nanmedian(ms)))
            A = np.c_[np.ones_like(ls), ls]
            coef, *_ = np.linalg.lstsq(A, dk, rcond=None)
            print(f"[rank] dkres_geom: spearman(dk, min_side)="
                  f"{spearmanr(dk, ms, nan_policy='omit').statistic:.4f} "
                  f"slope={coef[1]:.5f}/log2(px)", flush=True)
            ranks[name] = np.argsort(dk - A @ coef)
        else:
            raise ValueError(f"unknown RANK_BY entry: {name!r}")

    SIZES = [K if s.strip() == "K" else int(s) for s in _sz.split(",") if s.strip()]

    # --- sev-3 corrupt cells (raw z; acts recomputed per arm bank) -----------
    pos = {i: k for k, i in enumerate(test_ids)}
    corrupt_cells = []
    for fam in FAMILIES:
        cell = torch.load(CELL_ROOT / f"{fam}_s{SEV}.pt", map_location="cpu")
        idx = np.array([pos[i] for i in cell["image_ids"]])
        corrupt_cells.append((cell["clip_emb"].float().contiguous(), TEST_LAB[idx]))
        del cell
    print(f"[abl] cached {len(corrupt_cells)} sev-{SEV} cells", flush=True)

    classes = np.unique(FIT_LAB)

    def fit_subsample(seed: int):
        if not FIT_N or FIT_N >= FIT_EMB.shape[0]:
            return FIT_EMB, FIT_LAB
        per = max(1, FIT_N // len(classes))
        rng = np.random.default_rng(seed)
        keep = np.concatenate([
            rng.choice(ix, size=min(per, len(ix)), replace=False)
            for c in classes for ix in [np.where(FIT_LAB == c)[0]]])
        return FIT_EMB[keep], FIT_LAB[keep]

    _pool = {"emb": None}

    def crop_pool():
        if _pool["emb"] is None:
            _pool["emb"] = stack_segcrop_emb(CROP_BLOB)
            print(f"[native] crop pool: {_pool['emb'].shape[0]} crops", flush=True)
        return _pool["emb"]

    def native_bank(k_wanted: int, seed: int) -> torch.Tensor:
        f = out_cache / f"native_K{k_wanted}_seed{seed}.pt"
        if f.exists():
            return torch.load(f, map_location="cpu").float()
        Cn = centroids_from_segcrop(crop_pool(), k_wanted, random_state=seed, n_init=N_INIT)
        torch.save(Cn, f)
        print(f"  [native] built K={k_wanted} seed={seed} -> {tuple(Cn.shape)}", flush=True)
        return Cn

    def acts(emb: torch.Tensor, bank: torch.Tensor) -> np.ndarray:
        raw = (emb @ bank.t()) / (bank ** 2).sum(1)
        return torch.softmax(raw, dim=1).numpy()

    def fit_eval(bank: torch.Tensor, seed: int):
        xe, ye = fit_subsample(seed)
        xfit = acts(xe, bank)
        sc = StandardScaler().fit(xfit)
        clf = LogisticRegression(max_iter=MAX_ITER, n_jobs=-1, C=1.0)
        clf.fit(sc.transform(xfit), ye)
        clean = float(clf.score(sc.transform(acts(TEST_EMB, bank)), TEST_LAB))
        cor = [float(clf.score(sc.transform(acts(e, bank)), lab)) for e, lab in corrupt_cells]
        return clean, float(np.mean(cor)), float(np.std(cor)), int(np.max(clf.n_iter_)), len(ye)

    results_f = out_cache / "results.jsonl"
    done = {}
    if results_f.exists():
        for line in results_f.read_text().splitlines():
            r = json.loads(line)
            done[(r["rank"], r["K"], r["seed"])] = r
        print(f"[abl] resuming: {len(done)} fits cached", flush=True)

    arm_names = (["native"] if INCLUDE_NATIVE else []) + list(ranks)
    for r in SIZES:
        for seed in SEEDS:
            for arm in arm_names:
                key = (arm, int(r), seed)
                if key in done and done[key].get("fit_n") == FIT_N_EFF:
                    continue
                if _time_left() < 150:
                    print("[abl] time budget reached — exiting for next wave", flush=True)
                    _finalize(out_cache, FIT_N_EFF, SIZES, K)
                    return
                t0 = time.time()
                bank = (native_bank(r, seed) if arm == "native"
                        else C[torch.tensor(np.sort(ranks[arm][:r]), dtype=torch.long)])
                cl, co, cs, ni, nfit = fit_eval(bank, seed)
                rec = {"rank": arm, "K": int(r), "seed": seed,
                       "fit_n": FIT_N_EFF, "fit_split": FIT_SPLIT,
                       "clean_acc": cl, "corrupt_acc_sev3": co, "corrupt_std": cs,
                       "n_iter": ni, "wall_s": round(time.time() - t0, 1)}
                with results_f.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                done[key] = rec
                conv = "" if ni < MAX_ITER else f"  NOT CONVERGED({ni})"
                print(f"  K={r:>5} seed={seed} {arm:<11} clean={cl:.4f} "
                      f"corrupt={co:.4f} ±{cs:.4f}{conv}", flush=True)

    _finalize(out_cache, FIT_N_EFF, SIZES, K)


def _finalize(out_cache: Path, fit_n_eff: int, sizes, K) -> None:
    """Rebuild CSV + summary from the full results.jsonl (partial runs augment)."""
    results_f = out_cache / "results.jsonl"
    if not results_f.exists():
        print("[abl] nothing to finalize"); return
    rows = {}
    for line in results_f.read_text().splitlines():
        r = json.loads(line)
        if r.get("fit_n") != fit_n_eff:
            continue
        rows[(r["rank"], r["K"], r["seed"])] = r
    df = pd.DataFrame(list(rows.values()))
    if df.empty:
        print("[abl] no rows at fit_n", fit_n_eff); return
    df = df.sort_values(["rank", "K", "seed"]).reset_index(drop=True)
    df.to_csv(HERE / "ablation_capacity_matched.csv", index=False)
    agg = df.groupby(["rank", "K"]).agg(
        corrupt_mean=("corrupt_acc_sev3", "mean"),
        corrupt_std=("corrupt_acc_sev3", "std"),
        clean_mean=("clean_acc", "mean"),
    ).reset_index()

    out = {
        "method": "capacity_matched_A_native_vs_B_prune",
        "dataset": "cub", "family": "dcbm", "checkpoint": CHECKPOINT,
        "K_max": int(K), "sizes": [int(s) for s in sizes], "seeds": SEEDS,
        "sev": SEV, "fit_n": fit_n_eff, "fit_split": FIT_SPLIT,
        "eval_n": 5794, "eval_split": "test", "max_iter": MAX_ITER,
        "rank_by": RANK_BY, "dk_ranking": "dk (plain, all 10x5 cells; no hold-out)",
        "n_cells": len(FAMILIES) * len(SEVERITIES),
        "n_fits": len(df), "cells": agg.round(6).to_dict("records"),
        "margins": {},
    }
    for Kk in sorted(df["K"].unique()):
        sub = agg[agg["K"] == Kk].set_index("rank")
        rand = [sub.loc[f"rand{i}", "corrupt_mean"] for i in range(3) if f"rand{i}" in sub.index]
        if rand and "dk" in sub.index:
            out["margins"][int(Kk)] = {
                "dk_vs_random_pp": float((sub.loc["dk", "corrupt_mean"] - np.mean(rand)) * 100),
                "random_band": [float(min(rand)), float(max(rand))],
            }
            if "native" in sub.index:
                out["margins"][int(Kk)]["dk_vs_native_pp"] = float(
                    (sub.loc["dk", "corrupt_mean"] - sub.loc["native", "corrupt_mean"]) * 100)
    (HERE / "ablation_capacity_matched_summary.json").write_text(json.dumps(out, indent=2))
    print("[abl] summary:", json.dumps(out["margins"], indent=1), flush=True)


if __name__ == "__main__":
    main()

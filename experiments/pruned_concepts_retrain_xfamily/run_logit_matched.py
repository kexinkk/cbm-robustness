#!/usr/bin/env python
"""Logit-matched head: label-free compression of the deployed CUB DCBM head onto a pruned bank.

Version 1, 2026-11-18. 

For a kept set `keep` (K concepts, run.py::keep_ids, identical to the retrain arms):
  concept layer  deployed bank sliced to `keep` (run.py::sliced_art), softmax over the K kept concepts
  scaler         A (primary): StandardScaler re-fit on the clean fit split data["train"] (5,394 images,
                     the split the deployed scaler was fit on: n_samples_seen_ = 5394, mean/std match to 6e-7)
                 B: deployed proj_mean / proj_std restricted to `keep`
  head           ridge least squares onto the DEPLOYED logits on data["train"], no labels anywhere:
                     W, b = argmin ||X W + b - F.logits(z)||^2 + lam ||W||^2   (b unpenalized)
                 solved in float64 by SVD of the centered X; lam = lam_rel * mean diag(Xc^T Xc),
                 lam_rel in LAM_GRID (0 = minimum-norm least squares, rcond = max(N, K) * eps),
                 chosen by the lowest logit MSE against the deployed logits on data["val"] (600, label-free).
  zero (ref.)    deployed head + deployed scaler, softmax over the FULL bank, pruned standardized inputs set
                 to 0 (= clean training mean); same definition as cub_pruned_head_protocols/run.py::run_zero
                 (E18, thesis tab:rq2:protocols_cub "zero-out").
Gate (before any pruned arm): full bank, B at lam 0 reproduces the deployed test clean accuracy within 0.05 pp
(max |logit diff| reported), A full within 0.1 pp. Exit code 3 if it fails.
Evaluation: run.py::evaluate unchanged (clean + 50 cells, per-image correctness at sev 3).
Output: results/cub/dcbm/logitfit/<variant>_<arm>_seed<s>.json (+ .correct.npz), gate.json. Skip-if-exists.

    python run_logit_matched.py [--only A:dk128:0 ...]
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402
from cbm.families import Family  # noqa: E402
from common.runs import capture_context  # noqa: E402
from common.seeding import set_all_seeds  # noqa: E402

DS, FAM = "cub", "dcbm"
OUT = R.out_dir(DS, FAM) / "logitfit"
LAM_GRID = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
SEEDS = [0, 1, 2]
GATE_B_PP, GATE_A_PP = 0.05, 0.1
T0 = time.time()
CTX = capture_context(R.REPO)


# ------------------------------------------------------------------ data
class Ctx:
    def __init__(self):
        self.F = Family(DS, FAM, device="cpu")
        self.F.test_cell = functools.lru_cache(maxsize=None)(self.F.test_cell)
        self.data = R.load_data(self.F)
        self.K_full = int(self.F.art["proj_mean"].shape[-1])
        assert self.K_full == R.CFG["datasets"][DS]["families"][FAM]["K_full"]
        with torch.no_grad():
            self.L_tr = self.F.logits(self.data["train"][1]).double()     # deployed logits = targets
            self.L_va = self.F.logits(self.data["val"][1]).double()
        self.dep = json.loads((R.out_dir(DS, FAM) / "deployed.json").read_text())


def softmax_kept(art: dict, z: torch.Tensor) -> torch.Tensor:
    """Float64 softmax over the concepts of `art` (sliced bank)."""
    C = art["centroids"].double()
    return torch.softmax((z.double() @ C.t()) / (C ** 2).sum(1), dim=1)


def features(ctx: Ctx, keep: np.ndarray, variant: str):
    art = R.sliced_art(ctx.F.art, torch.as_tensor(keep))
    if variant == "A":
        sc = StandardScaler().fit(softmax_kept(art, ctx.data["train"][1]).numpy())
        mu, sd = torch.as_tensor(sc.mean_), torch.as_tensor(sc.scale_)
    elif variant == "B":
        mu, sd = art["proj_mean"].double(), art["proj_std"].double()
    else:
        raise ValueError(variant)
    return lambda z: (softmax_kept(art, z) - mu) / sd                    # noqa: E731


def fit_path(X: torch.Tensor, L: torch.Tensor, lams):
    """Ridge onto L for each lam_rel; intercept unpenalized (fit on centered data). float64."""
    xm, lm = X.mean(0), L.mean(0)
    Xc, Lc = X - xm, L - lm
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    UtL = U.t() @ Lc
    scale = float((S ** 2).sum() / X.shape[1])                           # mean diag of Xc^T Xc
    out = {}
    for lr in lams:
        lam = lr * scale
        if lam == 0.0:
            tol = max(X.shape) * torch.finfo(torch.float64).eps * S.max()
            f = torch.where(S > tol, 1.0 / S, torch.zeros_like(S))
        else:
            f = S / (S ** 2 + lam)
        W = Vh.t() @ (f[:, None] * UtL)                                  # [K, C]
        out[lr] = (W, lm - xm @ W, lam)
    rank = int((S > max(X.shape) * torch.finfo(torch.float64).eps * S.max()).sum())
    return out, scale, rank


def head(ctx: Ctx, keep, variant, lams=LAM_GRID):
    phi = features(ctx, keep, variant)
    Xtr, Xva = phi(ctx.data["train"][1]), phi(ctx.data["val"][1])
    path, scale, rank = fit_path(Xtr, ctx.L_tr, lams)
    mse = {lr: float(((Xva @ W + b - ctx.L_va) ** 2).mean()) for lr, (W, b, _) in path.items()}
    tr_mse = {lr: float(((Xtr @ W + b - ctx.L_tr) ** 2).mean()) for lr, (W, b, _) in path.items()}
    lr = min(mse, key=mse.get)
    W, b, lam = path[lr]
    fwd = lambda z: phi(z) @ W + b                                       # noqa: E731
    meta = {"lam": lr, "lam_abs": lam, "lam_scale": scale, "rank_Xc": rank,
            "val_logit_mse": mse[lr], "train_logit_mse": tr_mse[lr],
            "val_logit_mse_grid": {str(k): v for k, v in mse.items()},
            "train_logit_mse_grid": {str(k): v for k, v in tr_mse.items()}}
    return fwd, meta


def zero_head(ctx: Ctx, keep):
    """cub_pruned_head_protocols/run.py::run_zero (E18)."""
    F = ctx.F
    mask = torch.zeros(ctx.K_full)
    mask[torch.as_tensor(keep)] = 1.0
    W, b = F.art["W_g"].float(), F.art["b_g"].float()
    return (lambda z: (F.core.std_acts_from_emb(z.float(), F.art) * mask) @ W.t() + b), {}


# ------------------------------------------------------------------ cells
def cells():
    ks = R.CFG["datasets"][DS]["families"][FAM]["ks"]
    out = []
    for v in ("A", "B", "zero"):
        out.append((v, "full", 0))
        for K in ks:
            out.append((v, f"dk{K}", 0))
            out += [(v, f"rand{K}", s) for s in SEEDS]
    return out


def run_cell(ctx: Ctx, variant, arm, seed):
    js = OUT / f"{variant}_{arm}_seed{seed}.json"
    if js.exists():
        return
    t = time.time()
    set_all_seeds(seed)
    keep = R.keep_ids(DS, FAM, arm, seed, ctx.K_full)
    if arm != "full":                                  # identical subsets to the retrain arms
        rec = json.loads((R.out_dir(DS, FAM) / "runs" / f"{arm}_seed{seed}.json").read_text())
        assert rec["keep_ids"] == keep.tolist(), (arm, seed)
    fwd, meta = zero_head(ctx, keep) if variant == "zero" else head(ctx, keep, variant)
    cells_, correct = R.evaluate(ctx.F, fwd, ctx.data)
    sev = {s: float(np.mean([cells_[f"{c}_s{s}"] for c in R.CFG["corruptions"]])) for s in R.CFG["severities"]}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{variant}_{arm}_seed{seed}.correct.npz",
                        **{k: np.packbits(v) for k, v in correct.items()}, n=len(ctx.data["test"][2]))
    js.write_text(json.dumps({"ds": DS, "family": FAM, "variant": variant, "arm": arm, "seed": seed,
                              "K": len(keep), "keep_ids": keep.tolist(), **meta,
                              "recipe": {"kind": "logit_matched" if variant != "zero" else "zero_out",
                                         "lam_grid": LAM_GRID, "select": "val logit MSE vs deployed"},
                              "clean": cells_["clean"], "corrupt_sev3": sev[R.CFG["headline_severity"]],
                              "corrupt_by_sev": sev, "cells": cells_, "n_test": len(ctx.data["test"][2]),
                              "train_s": time.time() - t, "device": "cpu", **CTX,
                              "slurm_job": os.environ.get("SLURM_JOB_ID"),
                              "slurm_array": os.environ.get("SLURM_ARRAY_TASK_ID")}))
    print(f"[{variant}] {arm} s{seed}: K={len(keep)} lam={meta.get('lam')} clean {cells_['clean']:.4f} "
          f"sev3 {sev[3]:.4f} ({time.time() - t:.0f}s, total {time.time() - T0:.0f}s)", flush=True)


@torch.no_grad()
def gate(ctx: Ctx) -> bool:
    p = OUT / "gate.json"
    if p.exists():
        g = json.loads(p.read_text())
        print("[gate] cached:", json.dumps(g))
        return g["pass"]
    keep = np.arange(ctx.K_full)
    _, Xte, yte = ctx.data["test"]
    L_dep = ctx.F.logits(Xte).double()
    dep_clean = 100 * ctx.dep["clean"]
    g = {"deployed_clean_json": dep_clean,
         "deployed_clean_recomputed": 100 * float((L_dep.argmax(1) == yte).double().mean())}
    for v in ("A", "B"):
        for tag, lams in (("lam0", [0.0]), ("chosen", LAM_GRID)):
            fwd, meta = head(ctx, keep, v, lams)
            L = fwd(Xte)
            g[f"{v}_{tag}"] = {"lam": meta["lam"], "rank_Xc": meta["rank_Xc"],
                               "train_logit_mse": meta["train_logit_mse"], "val_logit_mse": meta["val_logit_mse"],
                               "clean": 100 * float((L.argmax(1) == yte).double().mean()),
                               "max_abs_logit_diff_test": float((L - L_dep).abs().max()),
                               "pred_agreement_test": float((L.argmax(1) == L_dep.argmax(1)).double().mean())}
            g[f"{v}_{tag}"]["clean_minus_deployed_pp"] = g[f"{v}_{tag}"]["clean"] - dep_clean
    g["pass_B"] = abs(g["B_lam0"]["clean_minus_deployed_pp"]) <= GATE_B_PP
    g["pass_A"] = abs(g["A_chosen"]["clean_minus_deployed_pp"]) <= GATE_A_PP
    g["pass"] = bool(g["pass_B"] and g["pass_A"])
    g.update(tol_B_pp=GATE_B_PP, tol_A_pp=GATE_A_PP, **CTX)
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(g, indent=1))
    print("[gate]", json.dumps(g, indent=1), flush=True)
    return g["pass"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="variant:arm:seed list (smoke test)")
    ap.add_argument("--gate-only", action="store_true")
    a = ap.parse_args()
    ctx = Ctx()
    if a.only:
        for x in a.only:
            v, arm, s = x.split(":")
            run_cell(ctx, v, arm, int(s))
        sys.exit(0)
    if not gate(ctx):
        print("[gate] FAILED: not running pruned arms", flush=True)
        sys.exit(3)
    if a.gate_only:
        sys.exit(0)
    for v, arm, s in cells():
        run_cell(ctx, v, arm, s)
    print(f"done ({time.time() - T0:.0f}s)")

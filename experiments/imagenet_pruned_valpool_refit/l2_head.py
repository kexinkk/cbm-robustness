#!/usr/bin/env python
"""Full-batch L-BFGS multinomial logistic head and the cached ImageNet cells it fits on.

Used by run_l2_sweep.py (the L2 refit rows of the head-protocol table). Loss = mean CE +
lam * sum_k pen_k ||W[:, k]||^2 (bias unpenalized); with pen = ones this is the uniform L2
penalty, and sklearn's C maps to lam = 1 / (2 C n_fit).

    python experiments/imagenet_pruned_valpool_refit/l2_head.py --prep     # cache cells + sev-3 pool (CPU, once)

The cache ($DCBM_DATA_DIR/l2_head/cells_imagenet.pt) holds the clean test z, all 50 corrupted
test cells in clean-test order and a seeded sev-3 corrupted-train pool (5,000 images per
corruption type, drawn from the fit subset).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as Fnn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from cbm.families import Family  # noqa: E402
from datasets.paths import DATA_DIR  # noqa: E402

CFG = {
    "corruption_set": "combined",
    "severities": [1, 2, 3, 4, 5],
    "select_severity": 3,
    "corrupt_pool": {"n_per_corruption": 5000, "seed": 0},
    "fit": {"optimizer": "lbfgs", "max_iter": 400, "history_size": 20,
            "tolerance_grad": 1.0e-6, "tolerance_change": 1.0e-10, "init_std": 1.0e-2},
}
STORE = DATA_DIR / "l2_head"
T0 = time.time()


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def prep(smoke=0):
    """Cells z in clean-test order + seeded sev-3 corrupted-train pool. Family-independent (OpenAI z)."""
    out = STORE / f"cells_imagenet{'_smoke' if smoke else ''}.pt"
    if out.exists():
        print(f"[skip] {out}"); return out
    STORE.mkdir(parents=True, exist_ok=True)
    F = Family("imagenet", "dcbm")
    ids_te, z_te, y_te = F.clean("test")
    if smoke:
        ids_te, z_te, y_te = ids_te[:smoke], z_te[:smoke], y_te[:smoke]
    row = {i: k for k, i in enumerate(ids_te)}
    corrs = resolve_corruptions(CFG["corruption_set"])
    sevs = CFG["severities"]
    names = [f"{c}_s{s}" for c in corrs for s in sevs]
    if smoke:
        names = [f"{c}_s3" for c in corrs[:2]]
    cells = torch.empty(len(names), len(ids_te), 512)
    for j, nm in enumerate(names):
        c, s = nm.rsplit("_s", 1)
        ids, z = F.test_cell(c, int(s))
        pos = torch.tensor([row.get(i, -1) for i in ids])
        keep = pos >= 0
        assert int(keep.sum()) == len(ids_te), f"{nm}: population mismatch"
        cells[j, pos[keep]] = z[keep]
        print(f"[prep] {nm} ({time.time() - T0:.0f}s)", flush=True)
    cp = CFG["corrupt_pool"]
    n_per = min(cp["n_per_corruption"], smoke // 10) if smoke else cp["n_per_corruption"]
    fit_ids, y_fit = F.fit_subset()
    g = torch.Generator().manual_seed(cp["seed"])
    pz, py, pt = [], [], []
    for ci, c in enumerate(corrs):
        ids, z, src = F.train_cell(c, CFG["select_severity"])
        assert ids == fit_ids, f"{c}: train cell order != fit subset"
        sel = torch.randperm(len(ids), generator=g)[:n_per]
        pz.append(z[sel]); py.append(y_fit[sel]); pt.append(torch.full((len(sel),), ci))
        print(f"[prep] pool {c} ({src})", flush=True)
    torch.save({"ids": ids_te, "y": y_te, "z_clean": z_te, "cell_names": names, "cells": cells,
                "pool_z": torch.cat(pz), "pool_y": torch.cat(py), "pool_tag": torch.cat(pt),
                "corruptions": corrs}, out)
    print(f"[prep] wrote {out}")
    return out


def fit_head(A, y, pen, lam, seed, device):
    fc = CFG["fit"]
    C, K = int(y.max()) + 1, A.shape[1]
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    W = (torch.randn(C, K, generator=g) * fc["init_std"]).to(device).requires_grad_(True)
    b = torch.zeros(C, device=device, requires_grad=True)
    pen = pen.to(device)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=fc["max_iter"], history_size=fc["history_size"],
                            tolerance_grad=fc["tolerance_grad"], tolerance_change=fc["tolerance_change"],
                            line_search_fn="strong_wolfe")
    n_eval = [0]

    def closure():
        opt.zero_grad()
        loss = Fnn.cross_entropy(A @ W.t() + b, y) + lam * (W.pow(2) * pen).sum()
        loss.backward()
        n_eval[0] += 1
        return loss

    t = time.time()
    opt.step(closure)
    with torch.no_grad():
        ce = float(Fnn.cross_entropy(A @ W.t() + b, y))
        loss = ce + lam * float((W.pow(2) * pen).sum())
    st = opt.state[opt._params[0]]
    gn = float(torch.cat([W.grad.flatten(), b.grad.flatten()]).abs().max())
    return W.detach(), b.detach(), {"n_iter": int(st.get("n_iter", -1)), "n_fun_eval": n_eval[0],
                                    "train_ce": ce, "loss": loss, "grad_max_abs": gn,
                                    "fit_seconds": time.time() - t,
                                    "w_sq_norm": float(W.detach().pow(2).sum())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    if a.prep:
        prep(a.smoke)

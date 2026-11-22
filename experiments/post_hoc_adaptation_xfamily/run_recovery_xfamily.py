#!/usr/bin/env python
"""G1 recovery driver (Tier-1: linear methods) — per family, own pipeline.

Each family (lfcbm | pcbm) derives its OWN activations a = std_acts_from_emb(z, art)
from the shared raw z (train from embed_corrupt_train_z.py, test from the cached
n=1000 test_clip_emb). We reuse z, never another family's activations.

Methods (Tier-1, no CONDA shim):
    b0            frozen deployed head (Δ anchor)
    restd         source-free: re-standardize each test cell by its own (μ,σ)
    cr            K×K ridge corrector W_r fit on train pairs (fit_recovery_single)
    lpr           head refit on pooled clean+corrupt train std-acts (ceiling)
    cr_lpr        CR corrector then head refit on recovered train acts
    restd_refit   ReStd then head refit on re-standardized corrupt-train acts

Fit at sev 3 (DCBM ch07 default training severity), pooled over 10 corruptions.
Eval on the n=1000 test cells at sev {1,3,5}, per-severity mean acc over 10 types.
CONDA-{LPA,CSA,CSA+LPA} land in Tier-2 (needs a per-family shim).

    python run_recovery_xfamily.py --dataset cifar10 --family lfcbm
    python run_recovery_xfamily.py --dataset cifar10 --family pcbm

2026-10-24 (RQ3 build): skin sets + SALF-CBM wired in; every method also scored on
the clean test cell; binary tasks add AUROC (logit difference) + balanced accuracy;
explain mode runs on the full test set by default, uses the margin row W_y − W_ȳ for
2-row heads, and reports a per-method same-class reference; run_config records the
model dir.
"""
from __future__ import annotations

import argparse
import os
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sklearn.metrics import balanced_accuracy_score  # noqa: E402

from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from decomposition.output_metrics import auc as binary_auc  # noqa: E402
from recovery.ridge import (  # noqa: E402
    DEFAULT_L2_REL, DEFAULT_LPR_L2_REL, logistic_l2, solve_ridge,
)
from recovery.pair_gen import _read_upstream_emb  # noqa: E402
from recovery.recovery.single import fit_recovery_single  # noqa: E402


# Ch 7 packages: code in ch7_diagnostics.py.
# exploss (A) evaluates the adapters (fit here, or loaded with --adapters); the other three need no fit.
CH7_NOFIT = ("restd_mixed", "moments", "translation")
CH7_MODES = ("exploss",) + CH7_NOFIT


# --- run provenance ---------------------------------------------------------
# Stamped into every summary.json so a result carries the solver/anchor/dtype
# that produced it. Without this, an anchor/solver *sweep* that reuses the same
# output path (no --tag) is indistinguishable on disk from a production run —
# which is exactly how the cub/dcbm.json anchor-sweep clobber (2026-09-20) went
# unnoticed. If you sweep a hyperparameter, ALWAYS pass a distinct --tag.
def _git_sha() -> str:
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(
            ["git", "-C", str(REPO_ROOT), "diff", "--quiet"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _run_config(args, rc, l2, model_dir=None) -> dict:
    """Provenance for the fit that produced this summary."""
    return {
        "model_dir": str(model_dir.relative_to(REPO_ROOT)) if model_dir else None,
        "fit_opt": args.fit_opt,
        "refit_anchor": args.refit_anchor,
        "anchor_sum": args.anchor_sum,
        "fit_dtype": args.fit_dtype,
        "refit_epochs": args.refit_epochs,
        "cr_l2_rel": rc.get("cr_l2_rel", DEFAULT_L2_REL),
        "lpr_l2_reg": l2,
        "tag": args.tag or None,
        "extra_methods": getattr(args, "extra_methods", "") or None,
        "lpr_val_frac": getattr(args, "lpr_val_frac", 0.0),
        "lpr_en": getattr(args, "lpr_en", None),
        "cr_clean_weight": getattr(args, "cr_clean_weight", None),
        "train_cell_root": rc.get("_train_cell_root"),
        "git_sha": _git_sha(),
    }


# --- family pipeline (each owns its forward) --------------------------------
def load_core(module: str):
    return importlib.import_module("cbm.families").import_core(module)


def _model_dir(fam_cfg, ds, bank):
    """Resolve a family's artifact dir. LF-CBM/PCBM keep their genericity layout
    (experiments/<exp>/<model>); DCBM's deployed bank lives under a different
    root (data/checkpoints/<exp>) with no model subdir, so `root` is optional
    and `model` may be absent."""
    fd = fam_cfg[ds]
    p = REPO_ROOT / fd.get("root", "experiments") / fd["exp"]
    return p / bank if bank else p


def _bank_K(art):
    """K for any family: pcbm/dcbm stamp n_concepts, lfcbm falls back to W_c."""
    if art.get("n_concepts"):
        return int(art["n_concepts"])
    return art["cavs"].shape[0] if "cavs" in art else art["W_c"].shape[0]


def _row_map(ids):
    return {i: k for k, i in enumerate(ids)}


def _clean_z(core, dataset: str, split: str):
    """Clean CLIP z + labels for any split (train/val/test), id-keyed, via the
    family core loader. Labels are in the family's sorted-class convention
    (load_emb_split → classes = sorted(unique names)), matching both
    iter_train_subset (fit subset) and the family head's output order."""
    ids, X, y, _ = core.load_emb_split(dataset, split)
    return list(ids), X.float(), _row_map(ids), y


def _test_cell(core, ds, fds, corr, sev, ev, population):
    """(ids, x) for one corrupted test cell. 'full' = the whole test split
    (ev.full_source / the family's own cells); 'subset' = the n=1000 stratified ids
    (ev.subset_source), taken from the family's own features where it has them."""
    if population == "full":
        return _cell(core, fds, "test", corr, sev,
                     REPO_ROOT / ev["full_source"][ds].format(corr=corr, sev=sev))
    sub = torch.load(REPO_ROOT / ev["subset_source"].format(ds=ds, corr=corr, sev=sev), map_location="cpu")
    sids = list(sub.get("image_ids", sub.get("ids")))
    if hasattr(core, "load_cell"):
        fids, fx = core.load_cell(fds, "test", corr, sev)
        frow = _row_map(fids)
        return sids, fx[[frow[i] for i in sids]]
    return sids, sub["clip_emb"]


def _cell(core, ds, kind, corr, sev, default_path):
    """(ids, x) for one corrupted cell. Feature families (CFM / LAION, scope v3.1
    §2.2) expose core.load_cell and read their own precomputed features; every
    other family reads the cached OpenAI z at `default_path` (unchanged)."""
    if hasattr(core, "load_cell"):
        return core.load_cell(ds, kind, corr, sev)
    cell = torch.load(default_path, map_location="cpu")
    return list(cell.get("image_ids", cell.get("ids"))), cell["clip_emb"]


# --- L2 multinomial-logistic head (LPR / refit) -----------------------------
# shards = list of (X_cpu [n,K], y_cpu [n], tf); tf None or a callable applied on
# device (fits on CR-recovered corrupt acts; clean shards pass tf=None, stay raw).
# Shards live on CPU; the pooled fit tensor is assembled on GPU once (one pool at
# a time — ~10 GB for imagenet K=4588 — then freed), and fit full-batch for the
# stable convergence a K-way logistic needs (minibatch Adam underfit LPR).
def fit_logistic_shards(shards, n_classes, K, *, l2, device, epochs=800, lr=0.02,
                        W_init=None, b_init=None, anchor=0.0, fit_dtype=torch.float32,
                        optimizer="adam", anchor_sum=False):
    """Head refit, warm-started from the deployed b0 head (W_init,b_init) and
    anchored to it (‖W−W₀‖² · anchor). LPR = *adapt* the existing head: warm-start
    + anchor keep it a true ceiling (≥ b0), preventing a high-capacity head
    (LF-CBM K=4589) from drifting below b0 by overfitting the train-corruption
    realization (which differs from the distributed test realization)."""
    Xs = [(sh[2](sh[0].to(device)) if sh[2] is not None else sh[0].to(device)) for sh in shards]
    X = torch.cat(Xs).to(fit_dtype); y = torch.cat([sh[1] for sh in shards]).to(device)
    del Xs
    W0 = (W_init.clone().to(device) if W_init is not None
          else torch.zeros(n_classes, K, device=device)).to(fit_dtype)
    W = W0.clone().requires_grad_(True)
    b = (b_init.clone() if b_init is not None else torch.zeros(n_classes)).to(device).to(fit_dtype).requires_grad_(True)
    lossf = torch.nn.CrossEntropyLoss()

    # Both penalties are SUMS over W. Historically the L2 used .sum() while the
    # anchor used .mean(), so `anchor` was silently divided by W.numel() (C*K):
    # anchor=1.0 acted as a sum-coefficient of 1/(200*1024) = 4.9e-6 on CUB, five
    # orders weaker than the value suggests. `anchor_sum=False` reproduces that
    # historical calibration EXACTLY (mean == sum/numel), so this is a clarity
    # fix with no change to any number; anchor_sum=True treats `anchor` as a
    # true sum-coefficient.
    anchor_coef = anchor if anchor_sum else anchor / W0.numel()

    def _obj():
        loss = lossf(X @ W.t() + b, y) + l2 * (W * W).sum()
        if anchor > 0:
            loss = loss + anchor_coef * ((W - W0) ** 2).sum()
        return loss

    if optimizer == "lbfgs":
        # Deterministic second-order solve with a convergence criterion, mirroring
        # `_fit_head` in {lfcbm,pcbm}/ablation.py and the ch07 CIFAR LPR branch.
        # Adam's fixed-epoch trajectory is what makes DCBM's under-determined
        # directions land differently on different GPU models.
        opt = torch.optim.LBFGS([W, b], max_iter=epochs, history_size=10,
                                line_search_fn="strong_wolfe",
                                tolerance_grad=1e-9, tolerance_change=1e-12)

        def _closure():
            opt.zero_grad()
            loss = _obj()
            loss.backward()
            return loss

        opt.step(_closure)
    else:
        opt = torch.optim.Adam([W, b], lr=lr)
        for _ in range(epochs):
            opt.zero_grad()
            _obj().backward(); opt.step()
    W, b = W.detach().clone().float(), b.detach().clone().float()
    del X, y, W0
    torch.cuda.empty_cache() if device == "cuda" else None
    return W, b


def fit_elastic_shards(shards, n_classes, K, *, lam, alpha, device, epochs=800, W_init=None, b_init=None,
                        fit_dtype=torch.float32, max_iter=8000, tol=1e-5):
    """Elastic-net multinomial logistic head: the GLM-SAGA objective LF-CBM / SALF-CBM deploy,
        mean CE(XW^T + b, y) + lam * (alpha * ||W||_1 + (1 - alpha) / 2 * ||W||_2^2),
    solved full-batch on the GPU by FISTA (accelerated proximal gradient; soft-threshold on W, b free),
    warm-started from the deployed head. Step 1/L with L = sigma_max(X)^2 / (2 n) + lam (1 - alpha)
    (softmax Hessian <= 1/2), sigma_max by 20 power iterations. Control for the Ch 7 LPR-penalty confound
    (2026-11-22): same pool as LPR, the deployed head's own penalty instead of the dense L2."""
    X = torch.cat([sh[0].to(device) for sh in shards]).to(fit_dtype)
    y = torch.cat([sh[1] for sh in shards]).to(device)
    n = X.shape[0]
    v = torch.randn(K, device=device, dtype=fit_dtype)
    for _ in range(20):
        v = X.t() @ (X @ v); v = v / v.norm()
    sigma2 = float((X @ v).norm() ** 2)
    L = sigma2 / (2 * n) + lam * (1 - alpha)
    eta = 1.0 / L
    W0 = (W_init.clone().to(device) if W_init is not None else torch.zeros(n_classes, K, device=device)).to(fit_dtype)
    b = (b_init.clone().to(device) if b_init is not None else torch.zeros(n_classes, device=device)).to(fit_dtype)
    W, Wp, tk = W0.clone(), W0.clone(), 1.0
    thr = eta * lam * alpha
    lossf = torch.nn.CrossEntropyLoss()

    def _obj(Wc, bc):
        return float(lossf(X @ Wc.t() + bc, y) + lam * (alpha * Wc.abs().sum() + (1 - alpha) / 2 * (Wc * Wc).sum()))
    prev = _obj(W, b); it = 0
    # at least `epochs` iterations, then run on (to max_iter) until the objective's relative decrease
    # over 50 iterations drops below tol -- the conservative 1/L step needs more than 800 steps
    for it in range(max_iter):
        if it >= epochs and it % 50 == 0:
            cur = _obj(W, b)
            if (prev - cur) / max(abs(prev), 1e-12) < tol:
                break
            prev = cur
        # momentum point
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2
        Y = W + ((tk - 1) / tn) * (W - Wp)
        P = torch.softmax(X @ Y.t() + b, dim=1)
        P[torch.arange(n, device=device), y] -= 1
        gW = (P.t() @ X) / n + lam * (1 - alpha) * Y
        gb = P.sum(0) / n
        Wn = Y - eta * gW
        Wn = torch.sign(Wn) * torch.clamp(Wn.abs() - thr, min=0)        # prox of lam*alpha*||.||_1
        b = b - eta * gb
        # adaptive restart (O'Donoghue & Candes 2015): drop the momentum when the step turns against it
        if os.environ.get("DCBM_EN_RESTART", "1") != "0" and float(((Y - Wn) * (Wn - W)).sum()) > 0:
            tn = 1.0
        Wp, W, tk = W, Wn, tn
        del P, gW, Y
    nnz = float((W != 0).float().mean())
    print(f"[fit] elastic net lam={lam} alpha={alpha} iters={it+1} eta={eta:.3g} obj={_obj(W, b):.5f} "
          f"nnz={nnz:.3f} (W0 nnz={float((W0 != 0).float().mean()):.3f})", flush=True)
    W, b = W.detach().float(), b.detach().float()
    del X, y, Wp
    torch.cuda.empty_cache() if device == "cuda" else None
    return W, b


# --- two-axis explanation metric (v3; port of dissociation_grid_v2.py) --------
KT = 5   # set per model in main() from the config entry's `topk` (Derm7pt 8-concept models: 3)


def _logits(a, art, core, W=None, b=None):
    return core.logits_from_std(a, art) if W is None else a @ W.t() + b


def _head_wb(art, core, W=None, b=None):
    """The (W,b) a method's φ is taken against: its refit head, else the b0 head."""
    if W is not None:
        return W, b
    return art["W_g"], art["b_g"]


def topphi(a, W, b, y):
    """(E,V,phi): top-KT concept indices+values of φ=W[y]·a (true-class contribution).
    2-row heads use the margin row W_y − W_ȳ (as RQ1b, concept_topk_stability/run.py):
    only the difference reaches the decision, and PCBM skin heads store [0; w]."""
    if W.shape[0] == 2:
        W = torch.stack([W[0] - W[1], W[1] - W[0]])
    phi = W[y] * a
    idx, vals = topk_stable(phi, KT)
    return idx, vals, phi


def topk_stable(x, k):
    """Top-k along dim 1 with ties broken by concept index (stable descending sort).
    torch.topk breaks ties differently on CPU and GPU; sparse heads give exact φ = 0
    ties (ImageNet PCBM 1.5 %, Derm7pt PCBM-CAV 82 % of images; 2026-10-24)."""
    vals, idx = torch.sort(x, dim=1, descending=True, stable=True)
    return idx[:, :k], vals[:, :k]


def jac5(A, B):
    inter = (A.unsqueeze(2) == B.unsqueeze(1)).any(2).sum(1).float()
    return inter / (2 * KT - inter)


def retention(E_ref, V_ref, E_a):
    w = V_ref.clamp(min=0)
    denom = w.sum(1)
    hit = (E_ref.unsqueeze(2) == E_a.unsqueeze(1)).any(2)
    out = (w * hit).sum(1) / denom.clamp_min(1e-12)
    out[denom <= 0] = float("nan")
    return out


def _ordinal_rank(x):
    order = x.argsort(1)
    ranks = torch.empty_like(x)
    ranks.scatter_(1, order, torch.arange(x.shape[1], dtype=x.dtype, device=x.device).expand_as(x))
    return ranks


def phi_spearman(pr, pt):
    rr = _ordinal_rank(pr); tt = _ordinal_rank(pt)
    rr = rr - rr.mean(1, keepdim=True); tt = tt - tt.mean(1, keepdim=True)
    return (rr * tt).sum(1) / (rr.norm(dim=1) * tt.norm(dim=1)).clamp_min(1e-12)


def restandardize(z, art, core):
    """Source-free ReStd: recompute (μ,σ) from THIS batch's raw scores."""
    raw = core.raw_acts_from_emb(z, art)
    return (raw - raw.mean(0, keepdim=True)) / (raw.std(0, keepdim=True) + 1e-6)


def _select_corruptions(spec: str, corrs: list[str]) -> list[str]:
    """Corruption subset for hold-out runs (added 2026-10-03). 'natural' = the 4
    Hendrycks types, 'sensor' = the 6 sensor types (combined-set order kept)."""
    from corruptions.corruption_eval import SENSOR_TRANSFORMS
    if spec == "all":
        return list(corrs)
    if spec == "natural":
        return [c for c in corrs if c not in SENSOR_TRANSFORMS]
    if spec == "sensor":
        return [c for c in corrs if c in SENSOR_TRANSFORMS]
    if spec.startswith("all-but:"):
        held = spec.split(":", 1)[1]
        assert held in corrs, held
        return [c for c in corrs if c != held]
    sel = spec.split(",")
    assert all(c in corrs for c in sel), sel
    return [c for c in corrs if c in sel]


def same_class_ref(E, y, ok, pairs=5, seed=0):
    """Same-class reference for the top-5 Jaccard (RQ1b, concept_topk_stability/
    diagnose_contribution.py): mean J over random pairs i ≠ j of clean images of the
    same class that the head classifies correctly. E = per-image top-5 under one head."""
    g = torch.Generator().manual_seed(seed)
    E, y, ok = E.cpu(), y.cpu(), ok.cpu()
    idx = ok.nonzero().squeeze(1)
    js = []
    for c in y[idx].unique():
        members = idx[y[idx] == c]
        if len(members) < 2:
            continue
        for _ in range(pairs):
            perm = members[torch.randperm(len(members), generator=g)]
            js.append(jac5(E[perm], E[torch.roll(perm, 1)]))
    return float(torch.cat(js).mean()) if js else float("nan")


def _run_explain(cfg, ds, fds, fam, bank, K, core, art, corrs, method_spec, args, t0, model_dir):
    """Two-axis v3 metric on the clean-correct population (port of
    dissociation_grid_v2). Per method: adapt_cost, corr_stability, fused jaccard5,
    phi Spearman — averaged over the stock-clean-correct images, then over cells.
    jac_cost / jac_stab (added 2026-10-07): unweighted top-5 Jaccard counterparts of
    adapt_cost / corr_stability, as in the ch07 notebook §3.
    2026-10-24: full test set by default (= RQ1b population; --explain-population
    subset keeps the old n=1000 run), per-severity means, and per method its
    same-class reference (clean images, method head) and clean accuracy."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ev = cfg["eval"]
    sevs = tuple(ev.get("severities", (1, 3, 5)))
    population = args.explain_population or ev.get("population", "full")
    _, X_te, row_te, y_te = _clean_z(core, fds, cfg["loaders"][ds]["eval_split"])
    W_g, b_g = art["W_g"], art["b_g"]
    keys = ("adapt_cost", "corr_stability", "jaccard5", "jac_cost", "jac_stab", "phi_spear")
    CH = 8192                                                    # row chunk for the rank metric
    z_full, y_full = X_te.to(device), y_te.to(device)
    with torch.no_grad():
        a = core.std_acts_from_emb(z_full, art)
        ok_full = _logits(a, art, core).argmax(1) == y_full
        E_ref_full, V_ref_full, _ = topphi(a, W_g, b_g, y_full)   # stock-clean promise
        ref, clean_acc = {}, {}
        for m, (fn, W_m, b_m) in method_spec.items():
            W, b = _head_wb(art, core, W_m, b_m)
            a = fn(z_full)
            ok_m = _logits(a, art, core, W_m, b_m).argmax(1) == y_full
            clean_acc[m] = float(ok_m.float().mean())
            ref[m] = same_class_ref(topphi(a, W, b, y_full)[0], y_full, ok_m)
        del a
    per_cell = {m: {} for m in method_spec}
    n_cell = None
    for c in corrs:
        for s in sevs:
            cids, xc = _test_cell(core, ds, fds, c, s, ev, population)
            n_cell = len(cids)
            rows = torch.tensor([row_te[i] for i in cids], device=device)
            z_co, z_cl, y = xc.float().to(device), z_full[rows], y_full[rows]
            ok, E_ref, V_ref = ok_full[rows], E_ref_full[rows], V_ref_full[rows]
            with torch.no_grad():
                for m, (fn, W_m, b_m) in method_spec.items():
                    W, b = _head_wb(art, core, W_m, b_m)
                    a_co, a_cl = fn(z_co), fn(z_cl)
                    E_a, V_a, phi_a = topphi(a_co, W, b, y)          # corrupted
                    E_ac, V_ac, phi_ac = topphi(a_cl, W, b, y)       # clean
                    cost = retention(E_ref, V_ref, E_ac)
                    stab = retention(E_ac, V_ac, E_a)
                    j5 = jac5(E_ref, E_a)                            # stock clean vs method corrupted
                    jc = jac5(E_ref, E_ac)                           # stock clean vs method clean
                    js = jac5(E_ac, E_a)                             # method clean vs method corrupted
                    psp = torch.cat([phi_spearman(phi_ac[r:r + CH], phi_a[r:r + CH])
                                     for r in range(0, len(y), CH)])
                    del a_co, a_cl, phi_a, phi_ac
                    okm = ok & ~torch.isnan(cost) & ~torch.isnan(stab)
                    if okm.any():
                        per_cell[m][f"{c}_s{s}"] = {
                            "adapt_cost": float(cost[okm].mean()),
                            "corr_stability": float(stab[okm].mean()),
                            "jaccard5": float(j5[ok].mean()), "jac_cost": float(jc[ok].mean()),
                            "jac_stab": float(js[ok].mean()), "phi_spear": float(psp[ok].mean())}
        print(f"[explain] {c} done ({time.time()-t0:.0f}s)", flush=True)

    def _mean(cells, k):
        v = [d[k] for d in cells if k in d]
        return round(sum(v) / len(v), 4) if v else None

    methods, per_sev = {}, {}
    for m, cells in per_cell.items():
        methods[m] = {k: _mean(cells.values(), k) for k in keys}
        methods[m]["same_class_ref"] = round(ref[m], 4)
        if methods[m]["jac_stab"] is not None:
            methods[m]["jac_stab_vs_ref"] = round(methods[m]["jac_stab"] - ref[m], 4)
        methods[m]["clean_acc"] = round(clean_acc[m], 4)
        per_sev[m] = {f"sev{s}": {k: _mean([d for kk, d in cells.items() if kk.endswith(f"_s{s}")], k)
                                  for k in keys} for s in sevs}
    rc = cfg["recovery"]
    summary = {"dataset": ds, "family": fam, "bank": bank, "K": K,
               "metric": "v3_two_axis", "topk": KT, "population": f"clean_correct_{population}",
               "n_test_per_cell": n_cell, "n_pop": int(ok_full.sum()), "severities": list(sevs),
               "run_config": _run_config(args, rc, rc["lpr_l2_reg"], model_dir),
               "methods": methods, "per_severity": per_sev,
               "per_cell": {m: {k: {kk: round(v, 4) for kk, v in d.items()} for k, d in cells.items()}
                            for m, cells in per_cell.items()}}
    suffix = "" if population == "full" else "_n1000"
    out = HERE / "recovery" / ds / f"{fam}{args.tag}_explain{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"[done] {out}")
    for m, d in summary["methods"].items():
        print(f"  {m:14s} " + "  ".join(f"{k}={v}" for k, v in d.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=("cifar10", "imagenet", "cub", "skincon", "derm7pt"))
    ap.add_argument("--family", required=True,
                    choices=("lfcbm", "pcbm", "dcbm", "lp", "zs", "cfm", "laion_lp", "laion_zs",
                             "slcbm", "salfcbm"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--anchor_sum", action="store_true",
                    help="interpret --refit_anchor as a sum-coefficient (matching the L2) "
                         "instead of the historical mean-reduced value")
    ap.add_argument("--refit_anchor", type=float, default=1.0,
                    help="‖W−W0‖² anchor coeff for the warm-started head refit")
    ap.add_argument("--refit_epochs", type=int, default=800)
    ap.add_argument("--fit_opt", choices=("adam", "lbfgs"), default="lbfgs",
                    help="logistic adapter solver. DEFAULT lbfgs (2026-09-20): deterministic, "
                         "run to a convergence criterion, and the solver ch07 CIFAR LPR and "
                         "{lfcbm,pcbm}/ablation._fit_head already use. Fixed-epoch Adam left "
                         "DCBM's under-determined directions to the optimizer trajectory, so "
                         "results depended on GPU model (CUB: lpr 3.49 pp, restd_refit 5.46 pp "
                         "between A100 and H100). Under lbfgs both drop to 0.01 pp, 800-vs-1600 "
                         "iterations agree to 0.03 pp, and accuracy IMPROVES (+2.0 / +1.1 pp), "
                         "i.e. Adam was also stopping short of the optimum.")
    ap.add_argument("--fit_dtype", choices=("float32", "float64"), default="float32",
                    help="dtype for the logistic adapter fits; float64 tests whether "
                         "DCBM's GPU-model-dependent LPR/ReStd(refit) results are a "
                         "float32 artifact on its rank-deficient basis")
    ap.add_argument("--tag", default="", help="suffix for the output json (sweep runs)")
    ap.add_argument("--fit-corruptions", default="all",
                    help="corruption hold-out (added 2026-10-03): which corruptions the pooled "
                         "(unified) adapters are FIT on. 'all' (default, production), 'natural', "
                         "'sensor', 'all-but:<name>', or a comma list")
    ap.add_argument("--eval-corruptions", default="all",
                    help="which corruptions are EVALUATED (same syntax as --fit-corruptions)")
    ap.add_argument("--out-subdir", default="",
                    help="write the summary under recovery/<ds>/<out-subdir>/ (hold-out runs)")
    ap.add_argument("--bank", default=None,
                    help="override the family model dir (e.g. model_mm/model_mmL for imagenet pcbm parity)")
    ap.add_argument("--mode", default="accuracy",
                    choices=("accuracy", "explain", "fit") + CH7_MODES,
                    help="accuracy = full-test acc grid; explain = two-axis v3 explanation metric; "
                         "fit = fit the adapters and save them to recovery/<ds>/adapters/<fam>.pt (2026-10-25, "
                         "used by experiments/ddi_natural_shift/score_adapters.py); "
                         "exploss / restd_mixed / moments / translation = Ch 7 packages A-D "
                         "(ch7_diagnostics.py, 2026-11-09; restd_refit excluded from their outputs)")
    ap.add_argument("--adapters", default=None,
                    help="load the fitted adapters (W_r, lpr, cr_lpr) from this .pt instead of fitting; "
                         "'saved' = recovery/<ds>/adapters/<fam>.pt (2026-11-09, Ch 7 Package A)")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap draws for the top-1 CI (accuracy mode)")
    # --- Ch 7 LPR / CR controls (2026-11-22, reviewer items; dev_docs/migration_2026-11-22_vast_lpr_control.md) ---
    ap.add_argument("--lpr-l2", type=float, default=None,
                    help="override config lpr_l2_reg (absolute L2 of LPR / CR+LPR / ReStd-refit): the lambda sweep")
    ap.add_argument("--lpr-val-frac", type=float, default=0.0,
                    help="hold out this stratified fraction of the fit ids (their clean AND sev-3 corrupted rows) "
                         "from every fit and score each method on it (summary['val_heldout']); lambda is then "
                         "selected on corrupted validation data, never on test")
    ap.add_argument("--extra-methods", default="",
                    help="comma list of control methods: lpr_clean (LPR recipe, clean rows only), "
                         "cr_id (CR ridge with (clean,clean) identity pairs; also cr_id_lpr), "
                         "lpr_en (elastic-net LPR, GLM-SAGA objective solved by FISTA; see --lpr-en)")
    ap.add_argument("--lpr-en", default="1e-4,0.99",
                    help="lam,alpha of lpr_en (LF-CBM ImageNet saga block: lam 1e-4; CUB 2e-4)")
    ap.add_argument("--save-adapters", action="store_true",
                    help="after fitting (any mode), also save the adapters incl. the control heads to "
                         "recovery/<ds>/adapters/<fam><tag>.pt, so explain / exploss can reload them with --adapters")
    ap.add_argument("--fit-only-lpr", action="store_true",
                    help="lambda-sweep economy: fit CR and LPR only (skip CR+LPR and ReStd-refit heads; "
                         "they are dropped from the summary)")
    ap.add_argument("--eval-severities", default=None,
                    help="comma list overriding eval.severities (e.g. 3,5 when only those cells are on disk)")
    ap.add_argument("--cr-clean-weight", type=float, default=1.0,
                    help="weight of the clean identity block in cr_id (1 = one clean shard vs the 10 corrupted shards)")
    ap.add_argument("--explain-population", choices=("full", "subset"), default=None,
                    help="explain-mode test population (default: config eval.population = full; "
                         "'subset' = the pre-2026-10-24 n=1000 run, written as *_explain_n1000.json)")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    device = args.device if torch.cuda.is_available() else "cpu"
    ds, fam = args.dataset, args.family
    rc = cfg["recovery"]
    rc["_train_cell_root"] = cfg["cache"].get("train_cell_root")   # provenance stamp
    fam_cfg = cfg["families"][fam]
    core = load_core(fam_cfg["module"])

    # feature-tree name (e.g. SL-CBM SkinCon-48 = slcbm_feats/skincon_allconcepts), as
    # failure_analysis.families.Family; z families and subset/train-z roots keep `ds`.
    fds = fam_cfg[ds].get("feat_ds", ds)
    global KT
    KT = int(fam_cfg[ds].get("topk", KT))
    bank = args.bank or fam_cfg[ds].get("model", "")
    model_dir = _model_dir(fam_cfg, ds, bank)
    art = core.load_artifacts(model_dir, device=device)
    K = _bank_K(art)
    corrs = resolve_corruptions(cfg["corruption_set"])
    fit_corrs = _select_corruptions(args.fit_corruptions, corrs)
    eval_corrs = _select_corruptions(args.eval_corruptions, corrs)
    if args.mode in ("explain",) + CH7_MODES:
        assert fit_corrs == eval_corrs == corrs, "hold-out splits are accuracy-mode only"
    assert not (args.adapters and args.mode == "fit"), "--adapters loads a fit; it cannot be combined with --mode fit"
    sev_fit = int(rc["adapt_severity"])
    train_z_root = REPO_ROOT / cfg["cache"]["train_z_root"] / ds
    # corrupted-train cells: seeded pools if configured (see config cache.train_cell_root)
    tcr = cfg["cache"].get("train_cell_root")
    train_cell_dir = Path(tcr.format(ds=ds)) if tcr else train_z_root
    test_z_root = REPO_ROOT / cfg["cache"]["test_z_root"] / ds
    t0 = time.time()

    def _std(z): return core.std_acts_from_emb(z, art)
    def _rs(z): return restandardize(z, art, core)

    # --- Ch 7 packages B-D (2026-11-09): stock and ReStd variants only, no adapter fit ---
    if args.mode in CH7_NOFIT:
        import ch7_diagnostics
        ch7_diagnostics.run_nofit(args.mode, cfg=cfg, ds=ds, fds=fds, fam=fam, bank=bank, K=K, core=core,
                                  art=art, corrs=corrs, method_spec={"b0": (_std, None, None),
                                                                     "restd": (_rs, None, None)},
                                  args=args, t0=t0, model_dir=model_dir, run_config=_run_config(
                                      args, rc, rc["lpr_l2_reg"], model_dir))
        return

    # --- fit-split activations (clean once; corrupt at sev_fit, 10 corruptions) ---
    # Memory-safe: per-cell acts held on CPU; CR streams K×K accumulators on GPU;
    # logistic heads fit by minibatch. Handles K=4588 (imagenet) without OOM.
    sub = torch.load(train_z_root / "subset.pt", map_location="cpu")
    fit_ids, y_fit = sub["ids"], sub["y"]
    rc["_n_fit_ids"] = len(fit_ids)     # _eval_modes has no fit_ids in scope (NameError since the 2026-11-09 split)
    n_classes = int(y_fit.max().item()) + 1
    l2 = rc["lpr_l2_reg"]   # absolute; relative-scaling attempt reverted 2026-09-20 (see below)
    if args.lpr_l2 is not None:          # lambda sweep (2026-11-22)
        l2 = float(args.lpr_l2); rc["lpr_l2_reg"] = l2
    extra_methods = [m for m in args.extra_methods.split(",") if m]
    extra: dict = {}
    if args.adapters:       # load the saved adapters instead of fitting (2026-11-09, Ch 7 Package A)
        ad_path = (HERE / "recovery" / ds / "adapters" / f"{fam}{args.tag}.pt" if args.adapters == "saved"
                   else Path(args.adapters))
        ad = torch.load(ad_path, map_location=device)
        assert int(ad["K"]) == K, (ad["K"], K)
        W_r = ad["W_r"].to(device).float()
        W_lpr, b_lpr = (t.to(device).float() for t in ad["lpr"])
        W_crlpr, b_crlpr = (t.to(device).float() for t in ad["cr_lpr"])
        extra = {m: (k, None if W is None else W.to(device).float(), None if b is None else b.to(device).float(),
                     None if M is None else M.to(device).float()) for m, (k, W, b, M) in ad.get("extra", {}).items()}
        rc["_adapters"] = {"path": str(ad_path.relative_to(REPO_ROOT)) if ad_path.is_relative_to(REPO_ROOT)
                           else str(ad_path), "fit_run_config": ad.get("run_config")}
        print(f"[fit] adapters loaded from {ad_path} ({time.time()-t0:.0f}s)", flush=True)
    else:
        W_r, W_lpr, b_lpr, W_crlpr, b_crlpr, W_rsr, b_rsr, extra = _fit_adapters(
            args, cfg, rc, ds, fds, fam, core, art, K, fit_ids, y_fit, n_classes, l2, fit_corrs, sev_fit,
            train_cell_dir, device, t0, extra_methods=extra_methods)

    if args.save_adapters and not args.adapters and not args.fit_only_lpr:
        out = HERE / "recovery" / ds / "adapters" / f"{fam}{args.tag}.pt"
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"W_r": W_r.cpu(), "lpr": (W_lpr.cpu(), b_lpr.cpu()), "cr_lpr": (W_crlpr.cpu(), b_crlpr.cpu()),
                    "restd_refit": (W_rsr.cpu(), b_rsr.cpu()), "K": K,
                    "extra": {m: (k, None if W is None else W.cpu(), None if b is None else b.cpu(),
                                  None if M is None else M.cpu()) for m, (k, W, b, M) in extra.items()},
                    "run_config": _run_config(args, rc, l2, model_dir)}, out)
        print(f"[fit] adapters saved -> {out.relative_to(REPO_ROOT)}", flush=True)
    # per-method forward spec: (acts from z, head W, head b). cr/cr_lpr correct the
    # standardized acts by W_r; refit methods carry their own head.
    def _cr(z): return core.std_acts_from_emb(z, art) @ W_r
    method_spec = {
        "b0": (_std, None, None), "restd": (_rs, None, None), "cr": (_cr, None, None),
        "lpr": (_std, W_lpr, b_lpr),
    }
    if W_crlpr is not None:
        method_spec["cr_lpr"] = (_cr, W_crlpr, b_crlpr)
    if not args.adapters and W_rsr is not None:
        method_spec["restd_refit"] = (_rs, W_rsr, b_rsr)
    for m, (kind, W_m, b_m, M_m) in extra.items():       # control methods (2026-11-22)
        fn = _std if kind == "std" else (lambda z, M=M_m: core.std_acts_from_emb(z, art) @ M)
        method_spec[m] = (fn, W_m, b_m)

    # --- MODE: exploss — Ch 7 Package A (+ gate G0), restd_refit excluded ---
    if args.mode == "exploss":
        import ch7_diagnostics
        method_spec.pop("restd_refit", None)
        ch7_diagnostics.run_exploss(cfg=cfg, ds=ds, fds=fds, fam=fam, bank=bank, K=K, core=core, art=art,
                                    corrs=corrs, method_spec=method_spec, args=args, t0=t0, model_dir=model_dir,
                                    run_config={**_run_config(args, rc, l2, model_dir),
                                                "adapters": rc.get("_adapters")})
        return

    # --- MODE: fit — save the fitted adapters (same fit as the accuracy / explain runs) ---
    if args.mode == "fit":
        out = HERE / "recovery" / ds / "adapters" / f"{fam}{args.tag}.pt"
        out.parent.mkdir(parents=True, exist_ok=True)
        assert not args.fit_only_lpr, "--mode fit saves all four adapters"
        torch.save({"W_r": W_r.cpu(), "lpr": (W_lpr.cpu(), b_lpr.cpu()), "cr_lpr": (W_crlpr.cpu(), b_crlpr.cpu()),
                    "restd_refit": (W_rsr.cpu(), b_rsr.cpu()), "K": K,
                    "extra": {m: (k, None if W is None else W.cpu(), None if b is None else b.cpu(),
                                  None if M is None else M.cpu()) for m, (k, W, b, M) in extra.items()},
                    "run_config": _run_config(args, rc, l2, model_dir)}, out)
        print(f"[done] {out} ({time.time()-t0:.0f}s)")
        return
    _eval_modes(args, cfg, ds, fds, fam, bank, K, core, art, corrs, eval_corrs, fit_corrs, method_spec,
                n_classes, sev_fit, l2, rc, t0, model_dir, device)


def _fit_adapters(args, cfg, rc, ds, fds, fam, core, art, K, fit_ids, y_fit, n_classes, l2, fit_corrs, sev_fit,
                  train_cell_dir, device, t0, extra_methods=()):
    """The adapter fit block of main() (moved into a function 2026-11-09, code unchanged): CR ridge W_r,
    LPR / CR+LPR / ReStd(refit) heads warm-started from the deployed head.

    2026-11-22 (Ch 7 controls): optional stratified hold-out of the fit ids (--lpr-val-frac; with 0 the
    masks are all-True and every number is unchanged) and the control methods of --extra-methods,
    returned as the 8th value {name: (acts_kind, W, b, M)}."""
    _, ztr_all, row_tr, _ = _clean_z(core, fds, cfg["loaders"][ds]["fit_split"])
    ztr = ztr_all[[row_tr[i] for i in fit_ids]].to(device)
    a_cl_tr = core.std_acts_from_emb(ztr, art).cpu()                 # (N,K) clean anchor
    n_classes = int(y_fit.max().item()) + 1

    # --- held-out validation rows (same ids in the clean and every corrupted shard) ---
    val_mask = torch.zeros(len(fit_ids), dtype=torch.bool)
    if args.lpr_val_frac > 0:
        g = torch.Generator().manual_seed(0)
        for c in range(n_classes):
            rows = (y_fit == c).nonzero().flatten()
            nv = int(round(args.lpr_val_frac * len(rows)))
            if nv:
                val_mask[rows[torch.randperm(len(rows), generator=g)[:nv]]] = True
    tr_mask, val_mask_d = ~val_mask, val_mask.to(device)
    y_tr, y_va = y_fit[tr_mask], y_fit[val_mask]
    a_cl_va, a_cl_tr = a_cl_tr[val_mask], a_cl_tr[tr_mask]
    y_fit = y_tr

    XtX = torch.zeros(K, K, device=device)
    XtY = torch.zeros(K, K, device=device)
    co_shards, restd_shards, val_shards = [], [], []
    for c in fit_corrs:
        cids, cz = _cell(core, fds, "train", c, sev_fit, train_cell_dir / f"{c}_sev{sev_fit}.pt")
        assert list(cids) == list(fit_ids), f"id order mismatch in {c}_sev{sev_fit}"
        z = cz.float().to(device)
        a_co = core.std_acts_from_emb(z, art)
        if val_mask.any():
            val_shards.append((a_co[val_mask_d].cpu(), y_va, c))
            a_co, z = a_co[~val_mask_d], z[~val_mask_d]
        a_cl = a_cl_tr.to(device)
        XtX += a_co.T @ a_co                                          # CR streaming
        XtY += a_co.T @ a_cl
        co_shards.append((a_co.cpu(), y_fit, None))
        restd_shards.append((restandardize(z, art, core).cpu(), y_fit, None))
        del z, a_co, a_cl
    W_r = solve_ridge(XtX, XtY, K, rc.get("cr_l2_rel", DEFAULT_L2_REL))
    clean_shard = [(a_cl_tr, y_fit, None)]
    print(f"[fit] {ds}/{fam} K={K} pool={len(fit_corrs)}×{len(fit_ids)} val={int(val_mask.sum())} "
          f"({time.time()-t0:.0f}s)", flush=True)

    # --- fit adapter heads (balanced clean+corrupt pools; warm-start from b0) ---
    W0, b0h = art["W_g"], art["b_g"]
    _kw = dict(l2=l2, device=device, W_init=W0, b_init=b0h, anchor=args.refit_anchor,
               epochs=args.refit_epochs,
               fit_dtype=torch.float64 if args.fit_dtype == "float64" else torch.float32,
               optimizer=args.fit_opt, anchor_sum=args.anchor_sum)
    W_lpr, b_lpr = fit_logistic_shards(clean_shard + co_shards, n_classes, K, **_kw)
    if args.fit_only_lpr:               # sweep economy (2026-11-22)
        W_crlpr = b_crlpr = W_rsr = b_rsr = None
    else:
        # CR+LPR: clean raw + corrupt passed through W_r (per-shard transform)
        co_rec_shards = [(X, y, (lambda xb: xb @ W_r)) for (X, y, _) in co_shards]
        W_crlpr, b_crlpr = fit_logistic_shards(clean_shard + co_rec_shards, n_classes, K, **_kw)
        W_rsr, b_rsr = fit_logistic_shards(restd_shards, n_classes, K, **_kw)
    print(f"[fit] adapters done ({time.time()-t0:.0f}s)", flush=True)

    # --- control methods (2026-11-22) ---
    extra = {}
    if "cr_id" in extra_methods:      # CR ridge that also asks M to be the identity on clean rows
        a_cl_d = a_cl_tr.to(device); G = a_cl_d.T @ a_cl_d; del a_cl_d
        W_r_id = solve_ridge(XtX + args.cr_clean_weight * G, XtY + args.cr_clean_weight * G, K,
                             rc.get("cr_l2_rel", DEFAULT_L2_REL)); del G
        extra["cr_id"] = ("cr", None, None, W_r_id)
        co_id_shards = [(X, y, (lambda xb, M=W_r_id: xb @ M)) for (X, y, _) in co_shards]
        Wx, bx = fit_logistic_shards(clean_shard + co_id_shards, n_classes, K, **_kw)
        extra["cr_id_lpr"] = ("cr", Wx, bx, W_r_id)
    if "lpr_clean" in extra_methods:  # same recipe, clean rows only: "better head" vs recovery
        Wx, bx = fit_logistic_shards(clean_shard, n_classes, K, **_kw)
        extra["lpr_clean"] = ("std", Wx, bx, None)
    if "lpr_en" in extra_methods:     # deployed-recipe penalty (elastic net) on the same pool
        lam, alpha = (float(v) for v in args.lpr_en.split(","))
        Wx, bx = fit_elastic_shards(clean_shard + co_shards, n_classes, K, lam=lam, alpha=alpha, device=device,
                                    W_init=W0, b_init=b0h, epochs=args.refit_epochs, fit_dtype=_kw["fit_dtype"])
        extra["lpr_en"] = ("std", Wx, bx, None)
        Wx, bx = fit_elastic_shards(clean_shard, n_classes, K, lam=lam, alpha=alpha, device=device,
                                    W_init=W0, b_init=b0h, epochs=args.refit_epochs, fit_dtype=_kw["fit_dtype"])
        extra["lpr_en_clean"] = ("std", Wx, bx, None)
    if extra:
        print(f"[fit] controls done: {sorted(extra)} ({time.time()-t0:.0f}s)", flush=True)

    # --- held-out validation scores (never test): what the lambda sweep selects on ---
    if val_shards:
        heads = {"b0": ("std", W0, b0h, None), "cr": ("cr", W0, b0h, W_r), "lpr": ("std", W_lpr, b_lpr, None),
                 **({} if W_crlpr is None else {"cr_lpr": ("cr", W_crlpr, b_crlpr, W_r)}), **extra}
        val = {"frac": args.lpr_val_frac, "n_val_ids": int(val_mask.sum()), "severity": sev_fit,
               "corrupt": {}, "clean": {}, "per_corruption": {}}
        with torch.no_grad():
            for m, (kind, Wm, bm, M) in heads.items():
                Wm = (W0 if Wm is None else Wm).to(device).float()      # head-less methods use b0's head
                bm = (b0h if bm is None else bm).to(device).float()
                def _acc(X, y):
                    a = X.to(device).float()
                    if kind == "cr": a = a @ M.to(device).float()
                    return float(((a @ Wm.t() + bm).argmax(1) == y.to(device)).float().mean())
                pc = {c: round(_acc(X, y), 4) for X, y, c in val_shards}
                val["per_corruption"][m] = pc
                val["corrupt"][m] = round(sum(pc.values()) / len(pc), 4)
                val["clean"][m] = round(_acc(a_cl_va, y_va), 4)
        rc["_val_heldout"] = val
        print("[val] " + "  ".join(f"{m}={val['corrupt'][m]}/{val['clean'][m]}" for m in val["corrupt"]), flush=True)
    return W_r, W_lpr, b_lpr, W_crlpr, b_crlpr, W_rsr, b_rsr, extra


def _eval_modes(args, cfg, ds, fds, fam, bank, K, core, art, corrs, eval_corrs, fit_corrs, method_spec,
                n_classes, sev_fit, l2, rc, t0, model_dir, device):
    """explain / accuracy modes of main() (moved into a function 2026-11-09, code unchanged)."""
    # --- MODE: explain — two-axis v3 metric on the n=1000 clean-correct pop -----
    if args.mode == "explain":
        _run_explain(cfg, ds, fds, fam, bank, K, core, art, corrs, method_spec, args, t0, model_dir)
        return

    # --- eval on the test set (DEFAULT: full 10k/50k; matches DCBM eval_full50k) ---
    # Every method is also scored on the clean test split ("clean": the clean cost of
    # an adapter, e.g. LF-CBM after refit). Binary tasks add AUROC + balanced accuracy.
    ev = cfg["eval"]
    population = ev.get("population", "full")
    sevs = tuple(ev.get("severities", (1, 3, 5)))
    if args.eval_severities:
        sevs = tuple(int(v) for v in args.eval_severities.split(","))
    binary = n_classes == 2
    mkeys = ("acc", "auc", "bal_acc") if binary else ("acc",)

    def _scores(z, y, rows=None):
        """Per-method scores; with `rows` (clean-test row of each image) also accumulates per-image
        correctness into hits[m] for the bootstrap CI (2026-10-24, R3-2)."""
        out = {}
        with torch.no_grad():
            for m, (fn, W_m, b_m) in method_spec.items():
                lg = _logits(fn(z), art, core, W_m, b_m).float()
                pred = lg.argmax(1)
                if rows is not None:
                    hits.setdefault(m, torch.zeros(len(y_te_all), device=device)).index_add_(
                        0, rows, (pred == y).float())
                d = {"acc": float((pred == y).float().mean())}
                if binary:
                    lc, yc = lg.cpu(), y.cpu()
                    d["auc"] = binary_auc(torch.softmax(lc, 1), yc, lc)
                    d["bal_acc"] = float(balanced_accuracy_score(yc.numpy(), pred.cpu().numpy()))
                out[m] = d
        return out

    _, X_te, row_te, y_te_all = _clean_z(core, fds, cfg["loaders"][ds]["eval_split"])
    hits: dict = {}                         # per method: Σ_cells correct, per clean-test row
    clean_hit = {}
    with torch.no_grad():
        for m, (fn, W_m, b_m) in method_spec.items():
            clean_hit[m] = (_logits(fn(X_te.to(device)), art, core, W_m, b_m).argmax(1) == y_te_all.to(device)).float()
    clean = _scores(X_te.to(device), y_te_all.to(device))
    n_eval, n_cells = None, 0
    per_cell: dict = {}                     # per_cell[metric][method][cell]
    for c in eval_corrs:
        for s in sevs:
            ids, cz = _test_cell(core, ds, fds, c, s, ev, population)
            n_eval = len(ids)
            rws = torch.tensor([row_te[i] for i in ids], device=device)
            y = y_te_all.to(device)[rws]                         # family-consistent labels
            n_cells += 1
            for m, d in _scores(cz.float().to(device), y, rws if population == "full" else None).items():
                for k, v in d.items():
                    per_cell.setdefault(k, {}).setdefault(m, {})[f"{c}_s{s}"] = None if v is None else round(v, 4)

    def _sev_means(cells):
        return {f"sev{s}": round(sum(v for kk, v in cells.items() if kk.endswith(f"_s{s}")) /
                                 sum(1 for kk in cells if kk.endswith(f"_s{s}")), 4) for s in sevs}

    summary = {"dataset": ds, "family": fam, "bank": bank, "K": K,
               "fit_severity": sev_fit, "n_fit_pool": len(fit_corrs) * rc.get("_n_fit_ids", 0),
               "fit_corruptions": fit_corrs, "eval_corruptions": eval_corrs,
               "eval_population": population, "n_eval_per_cell": n_eval, "n_test_clean": len(y_te_all),
               "severities": list(sevs), "n_corruptions": len(eval_corrs),
               "run_config": _run_config(args, rc, l2, model_dir),
               "val_heldout": rc.get("_val_heldout"),      # None unless --lpr-val-frac > 0 (2026-11-22)
               # `methods` / `per_cell` stay top-1 (schema readers); other metrics alongside
               "methods": {m: _sev_means(cells) for m, cells in per_cell["acc"].items()},
               "clean": {m: round(d["acc"], 4) for m, d in clean.items()},
               "per_cell": per_cell["acc"]}
    # --- 95 % bootstrap CI over test images (R3-2, 2026-10-24; top-1, full population) ---
    # mean over cells x images = mean over images of each image's per-cell mean, so one draw of
    # images resamples every cell at once; Δ vs stock is paired (same draw).
    if population == "full" and hits:
        g = torch.Generator(device="cpu").manual_seed(0)
        idx = torch.randint(0, len(y_te_all), (args.n_boot, len(y_te_all)), generator=g).to(device)
        ci = lambda v: [round(float(q), 4) for q in torch.quantile(v[idx].mean(1), torch.tensor([.025, .975], device=device))]
        per_img = {m: h / n_cells for m, h in hits.items()}
        summary["ci95"] = {m: {"mean_corrupted": ci(v), "delta_vs_stock": ci(v - per_img["b0"]),
                               "clean": ci(clean_hit[m]), "clean_cost": ci(clean_hit[m] - clean_hit["b0"])}
                           for m, v in per_img.items()}
        summary["ci95_spec"] = f"bootstrap over test images, {args.n_boot} draws, seed 0, same draw for all methods"
    for k in mkeys[1:]:
        summary[f"methods_{k}"] = {m: _sev_means(cells) for m, cells in per_cell[k].items()}
        summary[f"clean_{k}"] = {m: round(d[k], 4) for m, d in clean.items()}
        summary[f"per_cell_{k}"] = per_cell[k]
    out = HERE / "recovery" / ds / args.out_subdir / f"{fam}{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"[done] {out} ({time.time()-t0:.0f}s)")
    for k in mkeys:
        src = summary["methods"] if k == "acc" else summary[f"methods_{k}"]
        cl = summary["clean"] if k == "acc" else summary[f"clean_{k}"]
        print(f"[{k}]")
        for m, d in src.items():
            print(f"  {m:14s} clean={cl[m]}  " + "  ".join(f"{kk}={v}" for kk, v in d.items()))


if __name__ == "__main__":
    main()

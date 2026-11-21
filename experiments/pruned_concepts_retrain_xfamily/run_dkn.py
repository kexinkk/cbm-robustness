#!/usr/bin/env python
"""E17: scale-normalized d_k (dkn) pruning, all CUB families + ImageNet CFM / SALF-CBM.

dkn_k = d_k / sigma_k, with d_k exactly as in run.py / run_feature.py (mean over the 50 cells of
mean_x |a_k(corrupt) - a_k(clean)|, a = the raw activation d_k is defined on) and sigma_k = the
clean per-concept std of that same raw activation, on the same pool the shift is measured on:
  dkn    test pool  : dk_test.mean / std(clean test)        (paper convention, like dk)
  dknd   train pool : dk_train.mean / std(clean train pool) (disjoint pool, like dkd)
  locon_<c>_<K>     : dk_train without corruption c / std(clean train pool)  (like loco)
Why not art["proj_std"] (the deployed scaler's sigma): for DCBM the scaler lives on the softmax
output, not on the pre-softmax score d_k is measured on, so its units differ. The clean std of
the d_k activation is the one choice that is the same for all families; for the identity-layer
families (CFM / SALF / SL-CBM) and LF / PCBM it is the clean-test analogue of proj_std
(rho(std_test, proj_std) is persisted per family in dkn_meta.json).

Reuses the existing runners unchanged: run.py::run_cell (DCBM / LF / PCBM, train + eval in one go)
and run_feature.py::train_cell / phase_eval (feature families); only their keep_ids is swapped
for the dkn rankings. Existing results are never touched (new arms only, skip-if-exists).

Phases:
  stats  --ds D [--family F..]   results/<ds>/<fam>/{dkn_stats.npz, dkn_meta.json}
  cells  --ds D --cells-file P   pending (fam, arm, seed) lines
  train  --ds D --cells-file P   one shard per array task (run.py families: trains + evaluates)
  eval   --ds D [--family F..]   feature families: score the new heads (run_feature.phase_eval)
Version 1, 2026-11-01. Version 2, 2026-11-08: ImageNet SALF-CBM added (dkn arms only, J2).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pointbiserialr, spearmanr

import run as R3
import run_feature as R6

HERE = Path(__file__).resolve().parent
T0 = time.time()
OLD = {"dcbm", "lfcbm", "pcbm"}                     # run.py families (CUB)
FAMS = {"cub": ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"], "imagenet": ["cfm", "salfcbm"]}
LOCO_FAMS = {"cfm", "slcbm"}
CORRS = R6.CORRS


def out_dir(ds, fam):
    return HERE / "results" / ds / fam


def ks(ds, fam):
    return (R3.CFG if fam in OLD else R6.CFG)["datasets"][ds]["families"][fam]["ks"]


# ------------------------------------------------------------------ stats
@torch.no_grad()
def phase_stats(ds, fam):
    o = out_dir(ds, fam)
    if (o / "dkn_stats.npz").exists():
        print(f"[skip] {o / 'dkn_stats.npz'}")
        return
    from cbm.families import Family
    F = Family(ds, fam, device="cpu")
    _, Xte, _ = F.clean("test")
    if fam in OLD:
        _, Xtr, _ = F.clean("train")
        a_te, a_tr = R3.raw_acts(F, Xte), R3.raw_acts(F, Xtr)
        src = "clean('train')"
    else:
        _, Xtr, src = R6.clean_train_pool(F)
        a_te, a_tr = Xte, Xtr                       # identity concept layer
    a_te, a_tr = a_te.double(), a_tr.double()
    std_te, std_tr = a_te.std(0).numpy(), a_tr.std(0).numpy()
    zf_te, zf_tr = (a_te == 0).double().mean(0).numpy(), (a_tr == 0).double().mean(0).numpy()
    proj_std = F.art["proj_std"].reshape(-1).double().cpu().numpy()
    del a_te, a_tr, Xte, Xtr
    z = np.load(o / "dk_grids.npz")
    K = z["dk_test"].shape[0]
    live = z["live"] if "live" in z.files else np.ones(K, bool)
    dk, dkd = z["dk_test"].mean(axis=(1, 2)), z["dk_train"].mean(axis=(1, 2))
    div = lambda a, s: np.where(s > 0, a / np.where(s > 0, s, 1), np.inf)
    dkn, dknd = div(dk, std_te), div(dkd, std_tr)
    L = live
    rho = lambda a, b: float(spearmanr(a[L], b[L])[0])
    meta = {"K": K, "n_live": int(L.sum()), "sigma": "clean std of the d_k activation on the same pool",
            "train_clean_source": src,
            "n_zero_std_test": int((std_te[L] == 0).sum()), "n_zero_std_train": int((std_tr[L] == 0).sum()),
            "rho_dk_std": rho(dk, std_te), "rho_dkn_dk": rho(dkn, dk), "rho_dkn_std": rho(dkn, std_te),
            "rho_dknd_dkn": rho(dknd, dkn), "rho_dknd_dkd": rho(dknd, dkd),
            "rho_std_test_vs_proj_std": rho(std_te, proj_std),
            "proj_std_space": "softmax output (DCBM scaler)" if fam == "dcbm" else "raw activation (clean train)",
            "rho_dkn_zero_frac_test": rho(dkn, zf_te), "rho_dk_zero_frac_test": rho(dk, zf_te),
            "median_zero_frac_test": float(np.median(zf_te[L]))}
    lo = {}
    for c in CORRS:
        cols = [i for i, f in enumerate(z["families"]) if str(f) != c]
        lo[c] = rho(div(z["dk_train"][:, cols].mean(axis=(1, 2)), std_tr), dknd)
    meta["rho_locon_dknd_mean"], meta["rho_locon_dknd_min"] = float(np.mean(list(lo.values()))), float(min(lo.values()))
    liv = np.flatnonzero(L)
    o_dk, o_dkn = liv[np.argsort(dk[liv], kind="stable")], liv[np.argsort(dkn[liv], kind="stable")]
    meta["topk"] = {}
    for k in ks(ds, fam):
        s_dk, s_dkn = set(o_dk[:k]), set(o_dkn[:k])
        meta["topk"][str(k)] = {
            "overlap_dkn_dk": len(s_dk & s_dkn) / k,
            "median_std_dkn_keep": float(np.median(std_te[list(s_dkn)])),
            "median_std_dk_keep": float(np.median(std_te[list(s_dk)])),
            "median_std_all": float(np.median(std_te[L])),
            "median_zero_frac_dkn_keep": float(np.median(zf_te[list(s_dkn)])),
            "median_zero_frac_dk_keep": float(np.median(zf_te[list(s_dk)]))}
    if fam == "cfm":
        dead = ~live
        meta["dead_mask_clean_test_n"] = int(dead.sum())
        rare = (zf_te > 0.99) & L                   # fires on < 1 % of clean test images
        meta["near_dead_fire_lt1pct_n"] = int(rare.sum())
        if 0 < rare.sum() < L.sum():
            dk_f = np.where(np.isfinite(dkn), dkn, np.nan)[L]
            ok = np.isfinite(dk_f)
            meta["pbis_dkn_near_dead"] = float(pointbiserialr(rare[L][ok], np.argsort(np.argsort(dk_f[ok])))[0])
            for k in ks(ds, fam):
                meta["topk"][str(k)]["near_dead_in_dkn_keep"] = int(rare[o_dkn[:k]].sum())
                meta["topk"][str(k)]["near_dead_in_dk_keep"] = int(rare[o_dk[:k]].sum())
    np.savez(o / "dkn_stats.npz", std_test=std_te, std_train=std_tr, zero_frac_test=zf_te,
             zero_frac_train=zf_tr, proj_std=proj_std, dkn=dkn, dknd=dknd)
    (o / "dkn_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[stats] {ds}/{fam}: {json.dumps({k: v for k, v in meta.items() if k != 'topk'})}", flush=True)


# ------------------------------------------------------------------ arms
def split_arm(arm):
    if arm.startswith("locon_"):
        held, K = arm.removeprefix("locon_").rsplit("_", 1)
        return f"locon_{held}", int(K)
    for p in ("dknd", "dkn"):
        if arm.startswith(p) and arm[len(p):].isdigit():
            return p, int(arm[len(p):])
    raise ValueError(arm)


def ranking(ds, fam, pre):
    o = out_dir(ds, fam)
    z, s = np.load(o / "dk_grids.npz"), np.load(o / "dkn_stats.npz")
    K = z["dk_test"].shape[0]
    live = np.flatnonzero(z["live"]) if "live" in z.files else np.arange(K)
    if pre == "dkn":
        v = s["dkn"]
    elif pre == "dknd":
        v = s["dknd"]
    else:
        held = pre.removeprefix("locon_")
        cols = [i for i, f in enumerate(z["families"]) if str(f) != held]
        assert len(cols) == len(CORRS) - 1, held
        d, sd = z["dk_train"][:, cols].mean(axis=(1, 2)), s["std_train"]
        v = np.where(sd > 0, d / np.where(sd > 0, sd, 1), np.inf)
    return live[np.argsort(v[live], kind="stable")]       # inf (zero clean std) ranks last


def make_keep_ids(ds_fixed=None):
    def keep_ids(ds, fam, arm, seed, *_):
        pre, K = split_arm(arm)
        return np.sort(ranking(ds, fam, pre)[:K])
    return keep_ids


R3.keep_ids = make_keep_ids()                       # the runners look keep_ids up at call time
R6.keep_ids = make_keep_ids()


def all_cells(ds, fam):
    seeds = R6.CFG["seeds"]
    cells = [(f"dkn{K}", s) for K in ks(ds, fam) for s in seeds]
    if fam in LOCO_FAMS:
        for K in ks(ds, fam)[-R6.CFG["loco_ks"]:]:
            cells += [(f"dknd{K}", s) for s in seeds]
            cells += [(f"locon_{c}_{K}", s) for c in CORRS for s in seeds]
    return cells


def done(ds, fam, arm, seed):
    if fam in OLD:
        return (out_dir(ds, fam) / "runs" / f"{arm}_seed{seed}.json").exists()
    return R6.head_path(ds, fam, arm, seed).exists()


def write_cells(ds, fams, path):
    rows = [f"{f} {a} {s}" for f in fams for a, s in all_cells(ds, f) if not done(ds, f, a, s)]
    Path(path).write_text("\n".join(rows) + ("\n" if rows else ""))
    print(f"{len(rows)} pending cells -> {path}")


def phase_train(ds, cells_file, shard, nshards):
    lines = [l.split() for l in Path(cells_file).read_text().splitlines() if l.strip()]
    todo = [(f, a, int(s)) for f, a, s in lines][shard::nshards]
    from cbm.families import Family
    cache = {}
    for fam, arm, seed in todo:
        if done(ds, fam, arm, seed):
            continue
        if R6.budget_left() < 120:
            print("time budget reached; resubmit to continue")
            return
        if fam not in cache:
            F = Family(ds, fam, device="cpu")
            cache = {fam: (F, R3.load_data(F)) if fam in OLD else (F,)}
        if fam in OLD:
            R3.run_cell(ds, fam, arm, seed, *cache[fam])
        elif not R6.train_cell(ds, fam, arm, seed, cache[fam][0]):
            return
    print(f"train shard {shard}/{nshards} done ({time.time() - T0:.0f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["stats", "cells", "train", "eval"], required=True)
    p.add_argument("--ds", required=True)
    p.add_argument("--family", nargs="*", default=None)
    p.add_argument("--cells-file")
    p.add_argument("--shard", type=int, default=int(os.environ.get("SHARD_ID", 0)))
    p.add_argument("--nshards", type=int, default=int(os.environ.get("SHARD_COUNT", 1)))
    a = p.parse_args()
    fams = a.family or FAMS[a.ds]
    if a.phase == "stats":
        for f in fams:
            phase_stats(a.ds, f)
    elif a.phase == "cells":
        write_cells(a.ds, fams, a.cells_file)
    elif a.phase == "train":
        phase_train(a.ds, a.cells_file, a.shard, a.nshards)
    else:
        for f in fams:
            if f not in OLD:
                R6.phase_eval(a.ds, f)

#!/usr/bin/env python
"""CUB pruned-head protocols (E18) and family-penalty strength sweep (E19). Version 1, 2026-11-04.

cells, recipes (train_dcbm / train_saga) and evaluate() are imported from run C,
experiments/pruned_concepts_retrain_xfamily/run.py; keep_ids are read from run C's run files so
every subset equals the retrain row's subset.

Phases (one cell = one json, skip-if-exists):
  zero   deployed head kept; pruned standardized inputs set to 0 (= clean-train mean). DCBM:
         softmax over the full bank, then the deployed scaler (imagenet_dk_zero_out "mask").
  l2     multinomial L2 logistic (sklearn lbfgs) on the kept columns, standardized with the
         clean-train statistics of the head input (LF/PCBM: deployed column mean/std; DCBM:
         softmax over the kept concepts, mean/std on the same CUB train split the deployed
         scaler was fit on, = deployed scaler at the full bank). Fit on a stratified 90 % of
         CUB train, C swept; selection (a) sev-3 accuracy on the corrupted hold 10 %,
         (b) clean hold accuracy.
  reg    run C family recipe with strength = mult x deployed, fit on the full CUB train
         (DCBM early stopping on the 600 val as run C). Selection (a) sev-3 accuracy on the
         5,394 corrupted-train z (corrupted copies of the fit images), (b) clean val accuracy.

    python run.py --phase zero l2 reg [--family dcbm]      # shard of the cell list (SHARD_ID/COUNT)
    python run.py --list --phase reg                         # print the cell list
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments/imagenet_pruned_valpool_refit"))
from valpool_split import split_indices  # noqa: E402
from cbm.families import Family  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "retrain_xfamily", REPO / "experiments/pruned_concepts_retrain_xfamily/run.py")
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)

CFG = yaml.safe_load((HERE / "config.yaml").read_text())
RUNC = REPO / "experiments/pruned_concepts_retrain_xfamily/results/cub"
RES = HERE / "results"
CORR = rc.CFG["corruptions"]
T0 = time.time()


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


GIT = git_sha()


# ------------------------------------------------------------------ cells
def mult_tag(m) -> str:
    return f"x{float(m):g}"


def subsets(fam, ks):
    out = [("full", 0)]
    for K in ks:
        out += [(f"dk{K}", 0)] + [(f"rand{K}", d) for d in CFG["draws"]]
    return out


def cells(phases, fams):
    todo = []
    for fam in fams:
        fc = CFG["families"][fam]
        if "zero" in phases:
            todo += [("zero", fam, a, s, None) for a, s in subsets(fam, fc["ks"])]
        if "l2" in phases:
            todo += [("l2", fam, a, s, None) for a, s in subsets(fam, fc["ks"])]
        if "reg" in phases:
            K = fc["k_reg"]
            mults = list(CFG["reg"]["mults"]) + list((CFG["reg"].get("extra_mults") or {}).get(fam, []))
            for m in mults:
                for arm in ("full", f"dk{K}", f"rand{K}"):
                    todo += [("reg", fam, arm, s, m) for s in CFG["seeds"]]
            kc = CFG["reg"]["dcbm_kcurve"]
            if fam == "dcbm" and kc.get("mult") is not None:
                for Kc in kc["ks"]:
                    for arm in (f"dk{Kc}", f"rand{Kc}"):
                        todo += [("reg", fam, arm, s, kc["mult"]) for s in CFG["seeds"]]
    return todo


def out_path(phase, fam, arm, seed, mult=None, C=None) -> Path:
    if phase == "zero":
        return RES / fam / "zero" / f"{arm}_seed{seed}.json"
    if phase == "l2":
        return RES / fam / "l2" / f"C{C:g}" / f"{arm}_seed{seed}.json"
    return RES / fam / "reg" / mult_tag(mult) / f"{arm}_seed{seed}.json"


def cell_done(c) -> bool:
    phase, fam, arm, seed, mult = c
    if phase == "l2":
        return all(out_path("l2", fam, arm, seed, C=C).exists() for C in CFG["l2"]["Cs"])
    return out_path(phase, fam, arm, seed, mult).exists()


# ------------------------------------------------------------------ data
class Ctx:
    def __init__(self, fam):
        self.fam = fam
        self.F = Family("cub", fam, device="cpu")
        self.F.test_cell = functools.lru_cache(maxsize=None)(self.F.test_cell)
        self.F.train_cell = functools.lru_cache(maxsize=None)(self.F.train_cell)
        self.data = rc.load_data(self.F)
        self.K_full = int(self.F.art["proj_mean"].shape[-1])
        assert self.K_full == CFG["families"][fam]["K_full"], self.K_full
        ids_tr, _, ytr = self.data["train"]
        self.fit, self.hold = split_indices(ytr.numpy(), CFG["l2"]["hold"]["frac"], CFG["l2"]["hold"]["seed"])
        self.ctrain = {}
        for c in CORR:
            tid, tz, src = self.F.train_cell(c, CFG["headline_severity"])
            assert list(tid) == list(ids_tr), f"{c}: corrupted-train order != clean train"
            self.ctrain[c] = tz
            self.ctrain_src = src


def keep_ids(ctx: Ctx, arm, seed) -> np.ndarray:
    if arm == "full":
        return np.arange(ctx.K_full)
    rec = json.loads((RUNC / ctx.fam / "runs" / f"{arm}_seed{seed}.json").read_text())
    keep = np.asarray(rec["keep_ids"], dtype=np.int64)
    assert rec["arm"] == arm and rec["seed"] == seed
    return keep


@torch.no_grad()
def acc(fwd, z, y) -> float:
    pred = torch.cat([fwd(z[i:i + 4096]).argmax(1).cpu() for i in range(0, len(z), 4096)])
    return float((pred == y).float().mean())


def score(ctx: Ctx, fwd):
    cells_, correct = rc.evaluate(ctx.F, fwd, ctx.data)
    hs = CFG["headline_severity"]
    sev = {s: float(np.mean([cells_[f"{c}_s{s}"] for c in CORR])) for s in CFG["severities"]}
    return {"clean": cells_["clean"], "corrupt_sev3": sev[hs], "corrupt_by_sev": sev,
            "cells": cells_, "n_test": len(ctx.data["test"][2])}, correct


def write(path: Path, rec: dict, correct=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rec.update(git_sha=GIT, slurm_job=os.environ.get("SLURM_JOB_ID"),
               slurm_array=os.environ.get("SLURM_ARRAY_TASK_ID"))
    if correct is not None:
        np.savez_compressed(path.with_suffix(".correct.npz"),
                            **{k: np.packbits(v) for k, v in correct.items()}, n=rec["n_test"])
    path.write_text(json.dumps(rec))


# ------------------------------------------------------------------ E18 zero-out
def run_zero(ctx: Ctx, arm, seed):
    F = ctx.F
    keep = keep_ids(ctx, arm, seed)
    mask = torch.zeros(ctx.K_full)
    mask[torch.as_tensor(keep)] = 1.0
    W, b = F.art["W_g"].float(), F.art["b_g"].float()

    def fwd(z):
        return (F.core.std_acts_from_emb(z.float(), F.art) * mask) @ W.t() + b

    ev, correct = score(ctx, fwd)
    write(out_path("zero", ctx.fam, arm, seed),
          {"phase": "zero", "family": ctx.fam, "arm": arm, "seed": seed, "K": len(keep),
           "keep_ids": keep.tolist(), **ev}, correct)
    print(f"[zero] {ctx.fam} {arm} s{seed}: clean {ev['clean']:.4f} sev3 {ev['corrupt_sev3']:.4f}", flush=True)


# ------------------------------------------------------------------ E18 L2 refit
def l2_features(ctx: Ctx, keep):
    """Standardized kept-column head input (see module docstring)."""
    F = ctx.F
    art = rc.sliced_art(F.art, torch.as_tensor(keep))
    if ctx.fam == "dcbm":
        raw = lambda z: F.core.raw_acts_from_emb(z.float(), art)            # softmax over kept  # noqa: E731
        r = raw(ctx.data["train"][1]).double()
        mu, sd = r.mean(0).float(), r.std(0, unbiased=False).float()
        return lambda z: (raw(z) - mu) / sd                                   # noqa: E731
    return lambda z: F.core.std_acts_from_emb(z.float(), art)               # noqa: E731


def run_l2(ctx: Ctx, arm, seed):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    import warnings

    keep = keep_ids(ctx, arm, seed)
    feat = l2_features(ctx, keep)
    _, Xtr, ytr = ctx.data["train"]
    with torch.no_grad():
        A = feat(Xtr).numpy().astype(np.float64)
    fit, hold = ctx.fit, ctx.hold
    yh = ytr[torch.as_tensor(hold)]
    for C in CFG["l2"]["Cs"]:
        p = out_path("l2", ctx.fam, arm, seed, C=C)
        if p.exists():
            continue
        t = time.time()
        clf = LogisticRegression(C=float(C), max_iter=int(CFG["l2"]["max_iter"]), solver="lbfgs")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(A[fit], ytr.numpy()[fit])
            nonconv = any(issubclass(x.category, ConvergenceWarning) for x in w)
        assert list(clf.classes_) == list(range(len(clf.classes_))), "label gap in fit split"
        W = torch.tensor(clf.coef_, dtype=torch.float32)
        b = torch.tensor(clf.intercept_, dtype=torch.float32)
        fwd = lambda z: feat(z) @ W.t() + b                                   # noqa: E731
        hold_clean = acc(fwd, Xtr[torch.as_tensor(hold)], yh)
        hold_c = {c: acc(fwd, ctx.ctrain[c][torch.as_tensor(hold)], yh) for c in CORR}
        ev, correct = score(ctx, fwd)
        write(p, {"phase": "l2", "family": ctx.fam, "arm": arm, "seed": seed, "K": len(keep),
                  "keep_ids": keep.tolist(), "C": float(C), "n_iter": int(np.max(clf.n_iter_)),
                  "converged": not nonconv, "max_iter": int(CFG["l2"]["max_iter"]),
                  "n_fit": int(len(fit)), "n_hold": int(len(hold)),
                  "sel_a_hold_sev3": float(np.mean(list(hold_c.values()))), "sel_a_per_corr": hold_c,
                  "sel_b_hold_clean": hold_clean, "corrupt_train_source": ctx.ctrain_src,
                  "fit_s": time.time() - t, **ev}, correct)
        print(f"[l2] {ctx.fam} {arm} s{seed} C={C:g}: it {int(np.max(clf.n_iter_))}"
              f"{' NONCONV' if nonconv else ''} hold {hold_clean:.4f} hold-sev3 "
              f"{np.mean(list(hold_c.values())):.4f} test {ev['clean']:.4f} / {ev['corrupt_sev3']:.4f} "
              f"({time.time() - t:.0f}s)", flush=True)


# ------------------------------------------------------------------ E19 strength sweep
def run_reg(ctx: Ctx, arm, seed, mult):
    p = out_path("reg", ctx.fam, arm, seed, mult)
    keep = keep_ids(ctx, arm, seed)
    rec = dict(rc.CFG["datasets"]["cub"]["families"][ctx.fam]["recipe"])
    key = "lambda_1" if rec["kind"] == "adam_l1" else "lam"
    base = float(rec[key])
    rec[key] = base * float(mult)
    t = time.time()
    fwd, meta = (rc.train_dcbm if rec["kind"] == "adam_l1" else rc.train_saga)(ctx.F, keep, seed, rec, ctx.data)
    _, Xva, yva = ctx.data["val"]
    ytr = ctx.data["train"][2]
    sel_b = acc(fwd, Xva, yva)
    sel_a_c = {c: acc(fwd, ctx.ctrain[c], ytr) for c in CORR}
    ev, correct = score(ctx, fwd)
    write(p, {"phase": "reg", "family": ctx.fam, "arm": arm, "seed": seed, "K": len(keep),
              "keep_ids": keep.tolist(), "mult": float(mult), "strength": rec[key], "strength_key": key,
              "recipe": rec, **meta, "sel_a_train_sev3": float(np.mean(list(sel_a_c.values()))),
              "sel_a_per_corr": sel_a_c, "sel_b_val_clean": sel_b, "corrupt_train_source": ctx.ctrain_src,
              "train_s": time.time() - t, **ev}, correct)
    print(f"[reg] {ctx.fam} {arm} s{seed} x{mult:g}: val {sel_b:.4f} train-sev3 "
          f"{np.mean(list(sel_a_c.values())):.4f} test {ev['clean']:.4f} / {ev['corrupt_sev3']:.4f} "
          f"({time.time() - t:.0f}s)", flush=True)


# ------------------------------------------------------------------ driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", nargs="+", choices=["zero", "l2", "reg"], required=True)
    ap.add_argument("--family", nargs="*", default=list(CFG["families"]))
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SHARD_ID", 0)))
    ap.add_argument("--nshards", type=int, default=int(os.environ.get("SHARD_COUNT", 1)))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="*", help="phase:fam:arm:seed[:mult] (smoke)")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    if a.only:
        todo = []
        for x in a.only:
            ph, fam, arm, s, *m = x.split(":")
            todo.append((ph, fam, arm, int(s), float(m[0]) if m else None))
    else:
        todo = cells(a.phase, a.family)
    if a.list:
        for c in todo:
            print(c, "done" if cell_done(c) else "")
        print(f"{len(todo)} cells, {sum(map(cell_done, todo))} done")
        return
    todo = [c for c in todo[a.shard::a.nshards] if not cell_done(c)]
    todo.sort(key=lambda c: c[1])
    budget = float(os.environ.get("TIME_BUDGET_S", 1e9))
    ctx = None
    for c in todo:
        if time.time() - T0 > budget:
            print("time budget reached; resubmit to continue", flush=True)
            return
        phase, fam, arm, seed, mult = c
        if ctx is None or ctx.fam != fam:
            ctx = Ctx(fam)
            print(f"[ctx] {fam} loaded ({time.time() - T0:.0f}s)", flush=True)
        {"zero": lambda: run_zero(ctx, arm, seed), "l2": lambda: run_l2(ctx, arm, seed),
         "reg": lambda: run_reg(ctx, arm, seed, mult)}[phase]()
    print(f"shard {a.shard}/{a.nshards}: {len(todo)} cells done ({time.time() - T0:.0f}s)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""E20: tuned-L2 refit of pruned ImageNet banks (val-pool fit, C swept). Version 1, 2026-11-04.

with a uniform L2 penalty, fit full-batch with L-BFGS on GPU by
l2_head.py::fit_head (imported; cap raised to 2,000 iterations,
stop when the loss change per iteration < 1e-6). Loss = mean CE + lam ||W||^2 (bias free), so
sklearn's C maps to lam = 1 / (2 C n_fit). Grid = C in {0.01, 0.1, 1, 10, 100} plus the uniform-ridge
lam values the shift-aware experiment selected (clean-hold and sev-3 pool), so its full-bank row is
reproduced.

Inputs: kept columns of the deployed concept layer (Family("imagenet", fam), the registered
deployed models), standardized with clean-train statistics of the head input. LF-CBM / PCBM: the
deployed column mean / std. DCBM: softmax over the kept concepts (project convention for pruned
DCBM banks), mean / std on the 1.15M train split the deployed scaler was fit on (equal to the
deployed scaler at the full bank). keep_ids come from the E7 val-pool run files (dcbm/runs/*.pt,
family/runs/<fam>/*.json), i.e. the retrain subsets.

Fit pool = 90 % of the 128k val pool (valpool_split, seed 0), rule (b) = clean accuracy on the 10 %
hold; rule (a) = sev-3 accuracy on the corrupted ImageNet train pool (score_trainpool_sev3.load_pool,
50 img/class x 10 corruptions). Eval = full 50k clean + 50 cells (shift-aware cell cache).

    python run_l2_sweep.py --cell 3              # index into cells(); one json per lam, skip-if-exists
    python run_l2_sweep.py --list

Version 2, 2026-11-19 (protocol_kdagger_table): `--grid kdagger` indexes cells_kdagger() instead, the
retrain K grid at the sizes not yet run (d_k one fit, random three draws), fit only at the lam tags of
the the head-protocol table tuned C (KD_TAGS: the rule-(a) choice at K*, no re-tuning per size). keep_ids of a size
without an E7 run file are computed with the E7 runners' convention (keep_ids_computed); where the run
file exists it is still read, and the two agree (checked by `--check-keep`). Existing cells unchanged.

    python run_l2_sweep.py --grid kdagger --list
    python run_l2_sweep.py --grid kdagger --cell 5
    python run_l2_sweep.py --check-keep           # computed == E7 run-file keep_ids at K 400/1200 etc.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
from valpool_split import split_indices  # noqa: E402
from cbm.families import Family  # noqa: E402
from loaders.paths import DATA_DIR  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SA = _load("l2_head", HERE / "l2_head.py")
TP = _load("score_trainpool_sev3", HERE / "score_trainpool_sev3.py")

OUT = HERE / "l2_sweep"
STORE = DATA_DIR / "l2_sweep"
T0 = time.time()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CS = [0.01, 0.1, 1, 10, 100]
FIT = {"max_iter": 2000, "tolerance_change": 1.0e-6}
# family: (E7 key, K_sub, K_best, shift-aware uniform-ridge lam selected by clean hold / sev-3 pool)
FAM = {"dcbm": ("dcbm", 400, 1200, (5.179474679231202e-05, 0.00019306977288832496)),
       "lfcbm": ("lfcbm", 800, 3600, (0.0026826957952797246, 0.0026826957952797246)),
       "pcbm": ("pcbm_mmL", 800, 4000, (0.0007196856730011522, 0.0026826957952797246))}
# Bracket: LF-CBM / PCBM rule (a) chose the strongest grid lam (2.68e-3) -> one point above (2026-11-04)
EXTRA_LAM = {"lfcbm": [1e-2], "pcbm": [1e-2]}
VALPOOL = {"hold_frac": 0.1, "split_seed": 0}
# Version 2 (2026-11-19): retrain K grid, sizes without E20 cells; tags = the head-protocol table tuned C at K*
# (l2_sweep.json rule (a): DCBM full / d_k sa0.000193 (C 0.0225), random sa5.18e-05 (C 0.0837), both run
# for both arms; LF-CBM / PCBM sa0.00268 (C 0.00162) for every arm).
KD_GRID = {"dcbm": [50, 100, 200, 800, 1600],
           "lfcbm": [400, 1200, 1600, 2000, 2400, 2800, 3200, 4000],
           "pcbm": [400, 1200, 1600, 2000, 2400, 2800, 3200, 3600]}
KD_TAGS = {"dcbm": ["sa0.000193", "sa5.18e-05"], "lfcbm": ["sa0.00268"], "pcbm": ["sa0.00268"]}
SEV = 3
BUDGET_S = float(os.environ.get("TIME_BUDGET_S", 1e9))


def cells():
    out = []
    for fam, (_, ksub, kbest, _) in FAM.items():
        out.append((fam, "full", 0))
        for K in (ksub, kbest):
            out.append((fam, f"dk{K}", 0))
            out += [(fam, f"rand{K}", s) for s in (0, 1, 2)]
    return out


def cells_kdagger():
    out = []
    for fam, ks in KD_GRID.items():
        for K in ks:
            out.append((fam, f"dk{K}", 0))
            out += [(fam, f"rand{K}", s) for s in (0, 1, 2)]
    return out


def lam_grid(fam, n_fit):
    g = [(f"C{C:g}", 1.0 / (2.0 * C * n_fit), C) for C in CS]
    hold, pool = FAM[fam][3]
    g.append((f"sa{hold:.3g}", hold, 1.0 / (2.0 * hold * n_fit)))
    if pool != hold:
        g.append((f"sa{pool:.3g}", pool, 1.0 / (2.0 * pool * n_fit)))
    g += [(f"lam{l:.0e}", l, 1.0 / (2.0 * l * n_fit)) for l in EXTRA_LAM.get(fam, [])]
    return g


def _e7_file(fam, arm, seed) -> Path:
    if fam == "dcbm":
        return HERE / "dcbm" / "runs" / f"{arm}_seed{seed}.pt"
    return HERE / "family" / "runs" / FAM[fam][0] / f"{arm}_seed{seed}.json"


def keep_ids_computed(fam, arm, seed) -> np.ndarray:
    """keep_ids by the E7 runners' convention (version 2): DCBM = imagenet_pruned_bank_deployed_retrain
    resolve_bank (dk: concept_shift_table.csv sorted by d_k; rand: default_rng(seed).permutation(2048)),
    LF / PCBM = imagenet_pruned_concepts_family_retrain keep_ids (dk: family table argsort; rand:
    RandomState(1000 + seed)). Sorted, as keep_ids() returns."""
    import pandas as pd
    K = int("".join(ch for ch in arm if ch.isdigit()))
    DISJ = REPO / "experiments/imagenet_dk_disjoint_pool"                 # v3 (2026-11-24): dkd<K> = training-pool d_k
    if fam == "dcbm":
        if arm.startswith("rand"):
            ids = np.random.default_rng(seed).permutation(2048)[:K]
        elif arm.startswith("dkd"):
            ids = np.argsort(pd.read_csv(DISJ / "dcbm_concept_shift_table.csv")["d_k"].values).astype(int)[:K]
        else:
            t = pd.read_csv(REPO / "experiments/imagenet_concept_shift_robust_set/concept_shift_table.csv")
            ids = t.sort_values("d_k")["concept_id"].values.astype(int)[:K]
        return np.sort(np.asarray(ids, dtype=np.int64))
    exp = {"lfcbm": ("imagenet_lfcbm_genericity", "concept_shift_table.csv"),
           "pcbm": ("imagenet_pcbm_genericity", "mmL_concept_shift_table.csv")}[fam]
    K_full = 4589
    if arm.startswith("rand"):
        r = np.random.RandomState(1000 + seed).permutation(K_full)
    elif arm.startswith("dkd"):
        r = np.argsort(pd.read_csv(DISJ / {"lfcbm": "lfcbm_concept_shift_table.csv", "pcbm": "pcbm_mmL_concept_shift_table.csv"}[fam])["d_k"].values)
    else:
        r = np.argsort(pd.read_csv(REPO / "experiments" / exp[0] / exp[1])["d_k"].values)
    return np.sort(np.asarray(r[:K], dtype=np.int64))


def keep_ids(fam, arm, seed) -> np.ndarray:
    f = _e7_file(fam, arm, seed)
    if not f.exists():                                   # version 2: size without an E7 run file
        return keep_ids_computed(fam, arm, seed)
    if fam == "dcbm":
        rec = torch.load(f, map_location="cpu", weights_only=False)
    else:
        rec = json.loads(f.read_text())
    return np.sort(np.asarray(rec["keep_ids"], dtype=np.int64))


def git_sha():
    return SA.git_sha()


# ------------------------------------------------------------------ features
class Head:
    """Standardized kept-column head input for one family + keep set."""

    def __init__(self, F: Family, keep: np.ndarray):
        self.F, self.keep = F, keep
        art = F.art
        kt = torch.as_tensor(keep, device=DEV)
        self.full = len(keep) == art["proj_mean"].shape[-1]
        if F.fam == "dcbm":
            self.C = art["centroids"][kt].to(DEV).float()
            self.nsq = (self.C ** 2).sum(1)
            if self.full:
                self.mu, self.sd = art["proj_mean"].to(DEV).float(), art["proj_std"].to(DEV).float()
            else:
                self.mu, self.sd = self._dcbm_train_stats()
        else:
            a = dict(art)
            for k in ("W_c", "cavs", "intercepts"):
                if k in a:
                    a[k] = a[k][kt]
            if "norms" in a and torch.is_tensor(a["norms"]):
                a["norms"] = a["norms"][..., kt] if a["norms"].dim() > 1 else a["norms"][kt]
            a["proj_mean"], a["proj_std"] = art["proj_mean"][..., kt], art["proj_std"][..., kt]
            self.art = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in a.items()}

    def _raw_dcbm(self, z):
        return torch.softmax((z.to(DEV).float() @ self.C.t()) / self.nsq, dim=1)

    def _dcbm_train_stats(self):
        h = hashlib.sha1(np.asarray(self.keep).tobytes()).hexdigest()[:16]
        p = STORE / "dcbm_train_stats" / f"K{len(self.keep)}_{h}.pt"
        if p.exists():
            d = torch.load(p, map_location=DEV)
            assert np.array_equal(d["keep"], self.keep)
            return d["mu"].to(DEV), d["sd"].to(DEV)
        _, X, _ = self.F.clean("train")
        s1 = torch.zeros(len(self.keep), dtype=torch.float64, device=DEV)
        s2 = torch.zeros_like(s1)
        for i in range(0, len(X), 65536):
            r = self._raw_dcbm(X[i:i + 65536]).double()
            s1 += r.sum(0)
            s2 += (r ** 2).sum(0)
        n = len(X)
        mu = s1 / n
        sd = (s2 / n - mu ** 2).clamp_min(0).sqrt()
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"keep": self.keep, "mu": mu.float().cpu(), "sd": sd.float().cpu(), "n": n}, p)
        print(f"[stats] DCBM K={len(self.keep)} train stats on {n} images", flush=True)
        return mu.float(), sd.float()

    @torch.no_grad()
    def acts(self, z):
        out = []
        for i in range(0, len(z), 8192):
            zz = z[i:i + 8192].to(DEV).float()
            if self.F.fam == "dcbm":
                out.append((self._raw_dcbm(zz) - self.mu) / self.sd)
            else:
                out.append(self.F.core.std_acts_from_emb(zz, self.art))
        return torch.cat(out)


@torch.no_grad()
def acc_of(h: Head, z, y, W, b):
    ok = 0
    for i in range(0, len(z), 32768):
        ok += int(((h.acts(z[i:i + 32768]) @ W.t() + b).argmax(1) == y[i:i + 32768].to(DEV)).sum())
    return ok / len(z)


# ------------------------------------------------------------------ driver
_CACHE = {}


def shared():
    if not _CACHE:
        cache = torch.load(SA.STORE / "cells_imagenet.pt", map_location="cpu")
        pool, ypool = TP.load_pool()
        _CACHE.update(cache=cache, pool=pool, ypool=ypool)
        print(f"[shared] test cells {tuple(cache['cells'].shape)}, pool {len(pool)} x {len(ypool)} "
              f"({time.time() - T0:.0f}s)", flush=True)
    return _CACHE


def run_cell(fam, arm, seed, only_tags=None):
    odir = OUT / fam / f"{arm}_seed{seed}"
    F = Family("imagenet", fam, device=DEV)
    ids, X, y, _ = F.core.load_emb_split("imagenet", "val")
    fit, hold = split_indices(y.numpy(), VALPOOL["hold_frac"], VALPOOL["split_seed"])
    grid = lam_grid(fam, len(fit))
    if only_tags is not None:
        grid = [g for g in grid if g[0] in only_tags]
        assert len(grid) == len(only_tags), (only_tags, [g[0] for g in lam_grid(fam, len(fit))])
    todo = [g for g in grid if not (odir / f"{g[0]}.json").exists()]
    if not todo:
        print(f"[skip] {fam}/{arm}/s{seed} all lam done")
        return
    keep = keep_ids(fam, arm, seed)
    h = Head(F, keep)
    Af = h.acts(X[torch.as_tensor(fit)])
    yf = y[torch.as_tensor(fit)].to(DEV)
    Xh, yh = X[torch.as_tensor(hold)], y[torch.as_tensor(hold)]
    sh = shared()
    cache = sh["cache"]
    assert torch.equal(cache["y"], F.clean("test")[2]), "cell cache labels != family test labels"
    SA.CFG["fit"].update(FIT)
    meta = {"family": fam, "arm": arm, "seed": seed, "K": int(len(keep)), "keep_ids": keep.tolist(),
            "model_dir": str(F.model_dir), "n_fit": int(len(fit)), "n_hold": int(len(hold)),
            "valpool": VALPOOL, "fit_cfg": SA.CFG["fit"], "git_sha": git_sha(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_array": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "dcbm_stats": ("deployed scaler" if h.full else "softmax over kept, 1.15M train") if fam == "dcbm"
            else "deployed column mean/std"}
    odir.mkdir(parents=True, exist_ok=True)
    for tag, lam, C in todo:
        if time.time() - T0 > BUDGET_S:
            print(f"[budget] stop before {tag}; resubmit", flush=True)
            return
        t = time.time()
        W, b, info = SA.fit_head(Af, yf, torch.ones(Af.shape[1]), lam, seed, DEV)
        info["converged"] = info["n_iter"] < FIT["max_iter"]
        sel_b = acc_of(h, Xh, yh, W, b)
        per = {}
        n = len(sh["ypool"])
        for c, z in sh["pool"].items():
            per[c] = acc_of(h, z, sh["ypool"], W, b)
        cells_ = {"clean": acc_of(h, cache["z_clean"], cache["y"], W, b)}
        for j, nm in enumerate(cache["cell_names"]):
            cells_[nm] = acc_of(h, cache["cells"][j], cache["y"], W, b)
        corrs = sorted({nm.rsplit("_s", 1)[0] for nm in cache["cell_names"]})
        sev = {s: float(np.mean([cells_[f"{c}_s{s}"] for c in corrs])) for s in (1, 2, 3, 4, 5)}
        rec = {**meta, "lam_tag": tag, "lam": lam, "C": C, "fit": info, "n_iter": info["n_iter"],
               "sel_a_trainpool_sev3": float(np.mean(list(per.values()))), "sel_a_per_corr": per,
               "n_trainpool_per_corr": n, "sel_b_hold_clean": sel_b,
               "clean": cells_["clean"], "corrupt_sev3": sev[SEV], "corrupt_by_sev": sev,
               "cells": cells_, "n_test": len(cache["y"]), "seconds": time.time() - t}
        (odir / f"{tag}.json").write_text(json.dumps(rec))
        print(f"[done] {fam}/{arm}/s{seed} {tag} lam={lam:.2e} it={info['n_iter']} "
              f"({info['fit_seconds']:.0f}s fit) hold {sel_b:.4f} pool {rec['sel_a_trainpool_sev3']:.4f} "
              f"test {cells_['clean']:.4f} / {sev[SEV]:.4f} ({time.time() - T0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=int, default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--grid", choices=["e20", "kdagger"], default="e20")
    ap.add_argument("--check-keep", action="store_true")
    a = ap.parse_args()
    if a.check_keep:                                     # computed keep_ids == E7 run files where both exist
        n = 0
        for fam, (_, ksub, kbest, _) in FAM.items():
            for K in (ksub, kbest):
                for arm, s in [(f"dk{K}", 0)] + [(f"rand{K}", d) for d in (0, 1, 2)]:
                    if _e7_file(fam, arm, s).exists():
                        assert np.array_equal(keep_ids(fam, arm, s), keep_ids_computed(fam, arm, s)), (fam, arm, s)
                        n += 1
        print(f"keep_ids check: {n} E7 run files == computed convention")
        return
    cl = cells_kdagger() if a.grid == "kdagger" else cells()
    if a.list:
        for i, c in enumerate(cl):
            print(i, c, "e7-file" if _e7_file(*c).exists() else "computed")
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    i = a.cell if a.cell is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    if a.grid == "kdagger":
        run_cell(*cl[i], only_tags=KD_TAGS[cl[i][0]])
    else:
        run_cell(*cl[i])


if __name__ == "__main__":
    main()

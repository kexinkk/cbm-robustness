#!/usr/bin/env python
"""E21: (iv) PCBM-mmL full-data control block for k_sweep_tuned.md / .json. Version 1, 2026-11-04.

Family-recipe GLM-SAGA (alpha 0.99, 60 epochs, bs 256) on the 1.15M train split at lam = 2e-5 (x0.1 of the
deployed 2e-4), run by experiments/imagenet_pruned_concepts_family_retrain/run.py --lam-mult 0.1
(runs_lam0.1/pcbm_mmL/). Compared with the parent x1 retrain (runs/pcbm_mmL/), the E7 val-pool refit (x1) and
the E16 val-pool refit (x0.1). Deltas against the registered deployed head 72.12 / 49.72 (model_mmL_seed0).

    python aggregate_pcbm_fulldata.py     # rewrites the (iv) block of k_sweep_tuned.md in place
    python aggregate_pcbm_fulldata.py --bestval   # writes/rewrites the (v) block (best-val-epoch rerun)
Also called from aggregate_k_sweep.py (block()) so a full re-aggregation keeps it.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FR = REPO / "experiments/imagenet_pruned_concepts_family_retrain"
DEP = (72.12, 49.72)
ARMS = ("full", "dk4000", "dk800", "rand4000")
SEEDS = (0, 1, 2)
HEAD = "## (iv) PCBM-mmL full-data control (family recipe, 1.15M train split, lam x0.1 vs x1)"


def _runs(root, arm):
    v = []
    for s in SEEDS:
        f = root / "pcbm_mmL" / f"{arm}_seed{s}.json"
        if f.exists():
            d = json.loads(f.read_text())
            v.append((d["clean"], d["corrupt_sev3"]))
    return v


def _st(vals):
    if not vals:
        return {"clean": None, "corrupt": None, "clean_std": None, "corrupt_std": None, "n": 0}
    a = np.asarray(vals) * 100
    sd = a.std(0, ddof=1) if len(a) > 1 else np.zeros(2)
    return {"clean": float(a[:, 0].mean()), "corrupt": float(a[:, 1].mean()),
            "clean_std": float(sd[0]), "corrupt_std": float(sd[1]), "n": len(a)}


def block(cell=None):
    """(markdown lines, dict). `cell` = aggregate_k_sweep.cell for the val-pool rows (optional)."""
    if cell is None:
        spec = importlib.util.spec_from_file_location("agg_k", HERE / "aggregate_k_sweep.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        cell = m.cell
    f2 = lambda x, s=False: "–" if x is None else (f"{x:+.2f}" if s else f"{x:.2f}")  # noqa: E731
    ctl = {}
    for arm in ARMS:
        ctl[arm] = {"train1.15M_x1 (parent)": _st(_runs(FR / "runs", arm)),
                    "train1.15M_x0.1": _st(_runs(FR / "runs_lam0.1", arm)),
                    "valpool_x1 (E7)": cell("pcbm_mmL", "1", arm),
                    "valpool_x0.1 (E16)": cell("pcbm_mmL", "0.1", arm)}
    md = [HEAD, "",
          f"Deltas against the registered deployed head {DEP[0]:.2f} / {DEP[1]:.2f} (model_mmL_seed0). "
          "Parent x1 full bank = seed 0 only (deployed head is the full-bank reference). ± = seed std (SAGA shuffle; "
          "random = three draws). '–' = not run.", "",
          "| arm | fit pool, lam | clean | corrupted | − deployed clean / corr (pp) | n |", "|---|---|---|---|---|---|",
          f"| deployed head | 1.15M train, 2e-4 | {DEP[0]:.2f} | {DEP[1]:.2f} | | |"]
    for arm, d in ctl.items():
        for lab, c in d.items():
            if not c["n"]:
                continue
            dc = None if c["clean"] is None else c["clean"] - DEP[0]
            dx = None if c["corrupt"] is None else c["corrupt"] - DEP[1]
            md.append(f"| {arm} | {lab} | {f2(c['clean'])} ± {f2(c['clean_std'])} | {f2(c['corrupt'])} ± "
                      f"{f2(c['corrupt_std'])} | {f2(dc, 1)} / {f2(dx, 1)} | {c['n']} |")
    md.append("")
    for lab in ("train1.15M_x0.1", "train1.15M_x1 (parent)"):
        fb = ctl["full"][lab]
        for arm in ("dk4000", "dk800"):
            d = ctl[arm][lab]
            if fb["n"] and d["n"]:
                md.append(f"{arm} − full at {lab.split('_')[1].split(' ')[0]}: {d['clean'] - fb['clean']:+.2f} clean / "
                          f"{d['corrupt'] - fb['corrupt']:+.2f} corrupted (pp).")
    d, r = ctl["dk4000"]["train1.15M_x0.1"], ctl["rand4000"]["train1.15M_x0.1"]
    if d["n"] and r["n"]:
        md.append(f"dk4000 − rand4000 at x0.1: {d['clean'] - r['clean']:+.2f} clean / {d['corrupt'] - r['corrupt']:+.2f} corrupted (pp).")
    md.append("")
    return md, ctl


HEAD_V = "## (v) PCBM-mmL full-data control at lam x0.1, best-val-epoch selection (E21 rerun)"
JOBS_V = "8462527-8462531 on gpu_h100_short; 8462532-8462535 cancelled once all 12 cells were done"


def _cells(root, arm):
    out = []
    for s in SEEDS:
        f = root / "pcbm_mmL" / f"{arm}_seed{s}.json"
        if f.exists():
            d = json.loads(f.read_text())
            c50 = float(np.mean([v for k, v in d["cells"].items() if k != "clean"]))
            out.append(dict(seed=s, clean=d["clean"] * 100, corrupt=d["corrupt_sev3"] * 100, c50=c50 * 100,
                            best=d.get("best_epoch"), ep=d["epochs"], val=d["val_acc"] * 100,
                            fval=d.get("final_val_acc", float("nan")) * 100, job=d.get("slurm_job")))
    return out


def block_v():
    """(v): same 12 cells as (iv) train1.15M_x0.1, re-run with run.py --select best_val (runs_lam0.1_bestval/)."""
    root = FR / "runs_lam0.1_bestval"
    md = [HEAD_V, "",
          f"run.py --lam-mult 0.1 --select best_val (runs_lam0.1_bestval/, waves {JOBS_V}, 2026-11-07). Same recipe as "
          "(iv) x0.1 (GLM-SAGA alpha 0.99, step 0.1, lam 2e-5, 60 epochs, bs 256, 1.15M train split); the head kept is the "
          "epoch with the highest accuracy on the val split (10 % train hold-out, not test) instead of the final path point. "
          "corrupted = sev-3 mean over the 10 corruptions (as in (iv)); 50-cell = mean over all 50 corruption x severity "
          f"cells. Deltas against the deployed head {DEP[0]:.2f} / {DEP[1]:.2f}.", "",
          "| arm | seed | best epoch / run | val (best / final) | clean | corrupted | 50-cell |", "|---|---|---|---|---|---|---|"]
    st = {}
    for arm in ARMS:
        cs = _cells(root, arm)
        for c in cs:
            md.append(f"| {arm} | {c['seed']} | {c['best']} / {c['ep']} | {c['val']:.2f} / {c['fval']:.2f} | "
                      f"{c['clean']:.2f} | {c['corrupt']:.2f} | {c['c50']:.2f} |")
        if cs:
            a = np.array([[c["clean"], c["corrupt"], c["c50"]] for c in cs])
            sd = a.std(0, ddof=1) if len(a) > 1 else np.zeros(3)
            st[arm] = {"n": len(a), "clean": float(a[:, 0].mean()), "corrupt": float(a[:, 1].mean()),
                       "c50": float(a[:, 2].mean()), "clean_std": float(sd[0]), "corrupt_std": float(sd[1]),
                       "c50_std": float(sd[2]), "cells": cs}
    md += ["", "| arm | clean | corrupted | 50-cell | − deployed clean / corr (pp) | n |", "|---|---|---|---|---|---|"]
    for arm, d in st.items():
        md.append(f"| {arm} | {d['clean']:.2f} ± {d['clean_std']:.2f} | {d['corrupt']:.2f} ± {d['corrupt_std']:.2f} | "
                  f"{d['c50']:.2f} ± {d['c50_std']:.2f} | {d['clean'] - DEP[0]:+.2f} / {d['corrupt'] - DEP[1]:+.2f} | {d['n']} |")
    md.append("")
    if "full" in st:
        for arm in ("dk4000", "dk800", "rand4000"):
            if arm in st:
                d, f = st[arm], st["full"]
                md.append(f"{arm} − full at x0.1 best-val: {d['clean'] - f['clean']:+.2f} clean / "
                          f"{d['corrupt'] - f['corrupt']:+.2f} corrupted / {d['c50'] - f['c50']:+.2f} 50-cell (pp).")
    if "dk4000" in st and "rand4000" in st:
        d, r = st["dk4000"], st["rand4000"]
        md.append(f"dk4000 − rand4000 at x0.1 best-val: {d['clean'] - r['clean']:+.2f} clean / "
                  f"{d['corrupt'] - r['corrupt']:+.2f} corrupted (pp).")
    md.append("")
    return md, st


def main_v():
    md, st = block_v()
    out = HERE / "k_sweep_tuned.md"
    txt = out.read_text()
    if HEAD_V in txt:
        pre, rest = txt.split(HEAD_V, 1)
        rest = rest[rest.index("\n## "):] if "\n## " in rest else ""
        txt = pre.rstrip() + "\n\n" + rest.lstrip("\n")
    pre, post = txt.split("## Reading", 1)
    out.write_text(pre.rstrip() + "\n\n" + "\n".join(md) + "\n## Reading" + post)
    js = HERE / "k_sweep_tuned.json"
    d = json.loads(js.read_text())
    d["PCBM_fulldata_control_bestval"] = st
    js.write_text(json.dumps(d, indent=1))
    print("\n".join(md))


def main():
    md, ctl = block()
    out = HERE / "k_sweep_tuned.md"
    txt = out.read_text()
    if HEAD in txt:                                   # replace an existing (iv) block
        pre, rest = txt.split(HEAD, 1)
        rest = rest[rest.index("\n## "):] if "\n## " in rest else ""
        txt = pre.rstrip() + "\n\n" + rest.lstrip("\n")
    pre, post = txt.split("## Reading", 1)
    out.write_text(pre.rstrip() + "\n\n" + "\n".join(md) + "\n## Reading" + post)
    js = HERE / "k_sweep_tuned.json"
    d = json.loads(js.read_text())
    d["PCBM_fulldata_control"] = ctl
    js.write_text(json.dumps(d, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    import sys
    main_v() if "--bestval" in sys.argv else main()

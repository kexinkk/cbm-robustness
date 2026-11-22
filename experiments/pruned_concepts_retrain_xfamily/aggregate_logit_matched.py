#!/usr/bin/env python
"""Aggregate the logit-matched head (run_logit_matched.py), CUB DCBM. Version 1, 2026-11-18.

Prints a markdown table (rows K = 128 / 256 / 512 / 768 / 1024; clean and sev-3 % for logit-matched
A d_k, A random (mean ± std over 3 draws), B d_k, zero-out d_k, retrain d_k (runs/*.json, 3-seed mean;
K = 1024 = full-bank retrain), deployed) and per-K paired image bootstrap CIs at sev 3 for
(A d_k − deployed) and (A d_k − A random): per-image correctness averaged over the 10 sev-3 cells,
A random additionally averaged over its 3 draws; 2,000 resamples, seed 0 (aggregate.py::boot_ci).
Writes results/cub/dcbm/logitfit/summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from aggregate import CFG, CORRS, SEV, boot_ci, load_deployed, load_runs

HERE = Path(__file__).resolve().parent
RES = HERE / "results/cub/dcbm"
LF = RES / "logitfit"
KS = [128, 256, 512, 768, 1024]
SEEDS = [0, 1, 2]


def load(variant, arm, seed):
    p = LF / f"{variant}_{arm}_seed{seed}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    z = np.load(p.with_suffix("").as_posix() + ".correct.npz")
    n = int(z["n"])
    r["correct"] = {k: np.unpackbits(z[k])[:n].astype(bool) for k in z.files if k != "n"}
    return r


def arm(K, pre):
    return "full" if K == 1024 else f"{pre}{K}"


def sev3_img(r):
    return np.mean([r["correct"][f"{c}_s{SEV}"] for c in CORRS], axis=0)


def fmt(x, sd=None):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:.2f}" if sd is None else f"{x:.2f} ± {sd:.2f}"


def main():
    dep = load_deployed("cub", "dcbm")
    dep_c, dep_s = 100 * dep["clean"], 100 * dep["corrupt_by_sev"][str(SEV)]
    dep_img = np.mean([dep["correct"][f"{c}_s{SEV}"] for c in CORRS], axis=0)
    runs = load_runs("cub", "dcbm")
    gate = json.loads((LF / "gate.json").read_text())
    rows, out = [], {"gate": gate, "rows": []}
    for K in KS:
        a_dk = load("A", arm(K, "dk"), 0)
        b_dk = load("B", arm(K, "dk"), 0)
        z_dk = load("zero", arm(K, "dk"), 0)
        a_r = [load("A", arm(K, "rand"), s) for s in (SEEDS if K < 1024 else [0])]
        a_r = [r for r in a_r if r is not None]
        rt = [runs[(arm(K, "dk"), s)] for s in SEEDS if (arm(K, "dk"), s) in runs]
        o = {"K": K}
        for name, r in (("A_dk", a_dk), ("B_dk", b_dk), ("zero_dk", z_dk)):
            o[f"{name}_clean"] = 100 * r["clean"] if r else np.nan
            o[f"{name}_sev3"] = 100 * r["corrupt_sev3"] if r else np.nan
            o[f"{name}_lam"] = r.get("lam") if r else None
            o[f"{name}_val_logit_mse"] = r.get("val_logit_mse") if r else None
        for key, src in (("clean", "clean"), ("sev3", "corrupt_sev3")):
            v = [100 * r[src] for r in a_r]
            o[f"A_rand_{key}"] = float(np.mean(v)) if v else np.nan
            o[f"A_rand_{key}_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
            w = [100 * r[src] for r in rt]
            o[f"retrain_dk_{key}"] = float(np.mean(w)) if w else np.nan
        o["A_rand_lams"] = [r.get("lam") for r in a_r]
        o["retrain_n"] = len(rt)
        if a_dk:
            d = sev3_img(a_dk) - dep_img
            o["A_dk_minus_dep_sev3"], o["A_dk_minus_dep_sev3_ci"] = 100 * d.mean(), boot_ci(
                d, CFG["bootstrap"]["n"], CFG["bootstrap"]["seed"])
            if K < 1024 and len(a_r) == len(SEEDS):
                d = sev3_img(a_dk) - np.mean([sev3_img(r) for r in a_r], axis=0)
                o["A_dk_minus_A_rand_sev3"], o["A_dk_minus_A_rand_sev3_ci"] = 100 * d.mean(), boot_ci(
                    d, CFG["bootstrap"]["n"], CFG["bootstrap"]["seed"])
        out["rows"].append(o)
        ci = lambda k: (f"{o[k]:+.2f} [{o[k + '_ci'][0]:+.2f}, {o[k + '_ci'][1]:+.2f}]"   # noqa: E731
                        if k in o else "n/a")
        rows.append(
            f"| {K} | {fmt(o['A_dk_clean'])} / {fmt(o['A_dk_sev3'])} "
            f"| {fmt(o['A_rand_clean'], o['A_rand_clean_std'] if K < 1024 else None)} / "
            f"{fmt(o['A_rand_sev3'], o['A_rand_sev3_std'] if K < 1024 else None)} "
            f"| {fmt(o['B_dk_clean'])} / {fmt(o['B_dk_sev3'])} "
            f"| {fmt(o['zero_dk_clean'])} / {fmt(o['zero_dk_sev3'])} "
            f"| {fmt(o['retrain_dk_clean'])} / {fmt(o['retrain_dk_sev3'])} "
            f"| {dep_c:.2f} / {dep_s:.2f} | {ci('A_dk_minus_dep_sev3')} | {ci('A_dk_minus_A_rand_sev3')} "
            f"| {o['A_dk_lam']:g} / {'/'.join(f'{x:g}' for x in o['A_rand_lams'])} / {o['B_dk_lam']:g} |")
    hdr = ("| K | LM-A d_k | LM-A random (3 draws) | LM-B d_k | zero-out d_k | retrain d_k (3 seeds) | deployed "
           "| A d_k − dep., sev 3 [95% CI] | A d_k − A rand, sev 3 [95% CI] | lam_rel A d_k / A rand / B d_k |\n"
           "|---|---|---|---|---|---|---|---|---|---|")
    print("Cells: clean / sev-3 mean over the ten corruptions, top-1 %. K = 1024 = full bank (all arms = full).")
    print(hdr)
    print("\n".join(rows))
    g = gate
    print(f"\nGate: deployed clean {g['deployed_clean_json']:.2f}; B lam0 {g['B_lam0']['clean']:.2f} "
          f"(Δ {g['B_lam0']['clean_minus_deployed_pp']:+.3f} pp, max|Δlogit| {g['B_lam0']['max_abs_logit_diff_test']:.2e}, "
          f"agreement {g['B_lam0']['pred_agreement_test']:.4f}); A chosen lam {g['A_chosen']['lam']:g} "
          f"{g['A_chosen']['clean']:.2f} (Δ {g['A_chosen']['clean_minus_deployed_pp']:+.3f} pp, "
          f"max|Δlogit| {g['A_chosen']['max_abs_logit_diff_test']:.2e}); pass = {g['pass']}")
    (LF / "summary.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()

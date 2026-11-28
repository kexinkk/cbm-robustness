#!/usr/bin/env python
"""Summary tables + reproduction checks for the fine-K zero-out sweep. Version 1, 2026-11-19.

Reads results/<ds>_<fam>_zero_out_sweep.csv (+ _dk_correct.npz) written by run.py and writes
summary.json and summary.md. Deployed = the dk row at K = K_full (all concepts kept; checked
against the deployed reference). Per dataset x family:
  (1) smallest K < K_full with zero-out d_k clean >= deployed clean - tol (tol 0.5 / 1 / 2 pp),
      sev-3 gain over deployed there, paired per-image bootstrap CI (2,000 resamples)
  (2) argmax over K < K_full of the d_k sev-3 mean, clean cost, bootstrap CI
  (3) K values with clean >= deployed - 0.5 pp and sev-3 > deployed (as contiguous grid runs)
  (4) (1)-(3) for the random arm (mean of the three draws, rand_step grid), no CI
  (5) per-corruption sev-3 at the K of (1, 0.5 pp) vs deployed
Reading rules (fixed before the sweep) are applied verbatim and printed as the verdict.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
RES = HERE / "results"
CORR, SEVS, HS = CFG["corruptions"], CFG["severities"], CFG["headline_severity"]
S3 = [f"{c}_s{HS}" for c in CORR]
NAME = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "pcbm_mmL": "PCBM-mmL"}
DSN = {"cub": "CUB", "imagenet": "ImageNet"}


# ------------------------------------------------------------------ reproduction
def repro_cub(df, fam):
    ref = CFG["references"]["cub"]
    rows, K_full = [], int(df.K_full.iloc[0])
    dep = json.loads((REPO / ref["deployed"].format(fam=fam)).read_text())
    r = df[(df.arm == "dk") & (df.K == K_full)].iloc[0]
    cell_cols = [f"{c}_s{s}" for c in CORR for s in SEVS]
    d = max(abs(r[k] - dep["cells"][k]) for k in cell_cols)
    rows.append({"ref": "deployed.json", "arm": "full", "seed": 0, "K": K_full, "clean_ref": dep["cells"]["clean"],
                 "clean": r.clean, "sev3_ref": dep["corrupt_by_sev"][str(HS)], "sev3": r.corrupt_sev3,
                 "max_abs_diff_50cells": d})
    for K in CFG["datasets"]["cub"]["families"][fam]["check_ks"]:
        for arm, seeds in (("dk", [0]), ("rand", CFG["seeds_rand"])):
            for s in seeds:
                p = REPO / ref[fam].format(arm=f"{arm}{K}", seed=s)
                if not p.exists():
                    continue
                j = json.loads(p.read_text())
                r = df[(df.arm == arm) & (df.seed == s) & (df.K == K)].iloc[0]
                d = max(abs(r[k] - j["cells"][k]) for k in cell_cols)
                rows.append({"ref": str(p.relative_to(REPO)), "arm": arm, "seed": s, "K": K,
                             "clean_ref": j["clean"], "clean": r.clean, "sev3_ref": j["corrupt_sev3"],
                             "sev3": r.corrupt_sev3, "max_abs_diff_50cells": d})
    return rows


def repro_imagenet(df, fam):
    ref = pd.read_csv(REPO / CFG["references"]["imagenet"], float_precision="round_trip")
    ref = ref[(ref.family == fam) & (ref.variant == "mask")]
    rows = []
    for _, q in ref.iterrows():
        if q.arm == "full":
            arm, s = "dk", 0
        elif q.arm == "dk":
            arm, s = "dk", 0
        elif q.arm.startswith("rand"):
            arm, s = "rand", int(q.arm[4:])
        else:
            continue                                    # dk_hold3 / dk_disjoint: other rankings
        r = df[(df.arm == arm) & (df.seed == s) & (df.K == q.K)]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append({"ref": "imagenet_dk_zero_out/zero_out.csv", "arm": q.arm, "seed": s, "K": int(q.K),
                     "clean_ref": q.clean, "clean": r.clean, "sev3_ref": q.corrupt_sev3, "sev3": r.corrupt_sev3,
                     "allsev_ref": q.corrupt_all_sev, "allsev": r.corrupt_all_sev,
                     "max_abs_diff_50cells": max(abs(q.clean - r.clean), abs(q.corrupt_sev3 - r.corrupt_sev3),
                                                 abs(q.corrupt_all_sev - r.corrupt_all_sev))})
    return rows


# ------------------------------------------------------------------ bootstrap
def load_correct(ds, fam):
    z = np.load(RES / f"{ds}_{fam}_dk_correct.npz")
    N, Ks = int(z["N"]), z["dk_K"]
    ok = {t: np.unpackbits(z[t], axis=1, count=N).astype(bool) for t in ["clean"] + S3}
    return Ks, ok


def boot(d, n, seed, batch=100):
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(0, n, batch):
        m = min(batch, n - i)
        idx = rng.integers(0, len(d), size=(m, len(d)))
        out[i:i + m] = d[idx].mean(1)
    return out


def paired_ci(Ks, ok, K, K_full):
    j, j0 = int(np.where(Ks == K)[0][0]), int(np.where(Ks == K_full)[0][0])
    d3 = np.mean([ok[t][j].astype(float) - ok[t][j0] for t in S3], axis=0)     # per-image sev-3 gain
    dc = ok["clean"][j].astype(float) - ok["clean"][j0]
    b = CFG["bootstrap"]
    b3, bc = boot(d3, b["n"], b["seed"]), boot(dc, b["n"], b["seed"] + 1)
    return {"sev3_gain_pp": 100 * d3.mean(), "sev3_ci_pp": [100 * np.percentile(b3, 2.5), 100 * np.percentile(b3, 97.5)],
            "clean_delta_pp": 100 * dc.mean(), "clean_ci_pp": [100 * np.percentile(bc, 2.5), 100 * np.percentile(bc, 97.5)]}


# ------------------------------------------------------------------ analysis
def runs(flag, ks):
    """Contiguous runs (on the evaluated K grid) of K values where flag is True -> 'a-b' strings."""
    out, start, prev = [], None, None
    for f, k in zip(flag, ks):
        if f and start is None:
            start = k
        if not f and start is not None:
            out.append((start, prev))
            start = None
        prev = k
    if start is not None:
        out.append((start, prev))
    return [f"{a}" if a == b else f"{a}-{b}" for a, b in out]


def analyse(curve, dep, K_full):
    """curve: DataFrame K, clean, corrupt_sev3 (+ per corruption), sorted by K, K < K_full."""
    res = {}
    for tol in CFG["parity_pp"]:
        hit = curve[curve.clean >= dep.clean - tol / 100]
        if hit.empty:
            res[f"parity_{tol}"] = None
            continue
        r = hit.iloc[0]
        res[f"parity_{tol}"] = {"K": int(r.K), "keep_frac": r.K / K_full, "clean": 100 * r.clean,
                                "clean_delta_pp": 100 * (r.clean - dep.clean), "sev3": 100 * r.corrupt_sev3,
                                "sev3_gain_pp": 100 * (r.corrupt_sev3 - dep.corrupt_sev3),
                                "per_corr_s3": {c: 100 * r[f"{c}_s{HS}"] for c in CORR}}
    r = curve.loc[curve.corrupt_sev3.idxmax()]
    res["argmax_sev3"] = {"K": int(r.K), "keep_frac": r.K / K_full, "clean": 100 * r.clean,
                          "clean_delta_pp": 100 * (r.clean - dep.clean), "sev3": 100 * r.corrupt_sev3,
                          "sev3_gain_pp": 100 * (r.corrupt_sev3 - dep.corrupt_sev3)}
    flag = ((curve.clean >= dep.clean - 0.005) & (curve.corrupt_sev3 > dep.corrupt_sev3)).values
    win = curve[flag]
    res["window"] = {"Ks": [int(k) for k in win.K], "runs": runs(flag, [int(k) for k in curve.K]),
                     "max_gain_pp": float(100 * (win.corrupt_sev3.max() - dep.corrupt_sev3)) if len(win) else None}
    return res


def verdict(ds, fam, dk):
    p, w = dk["parity_0.5"], dk["window"]
    parity_pos = bool(w["Ks"])
    if p is None:
        return "no K < K_full reaches clean parity (0.5 pp); the in-place gain is paid for in clean accuracy", parity_pos
    g, lo = p["sev3_gain_pp"], p.get("ci", {}).get("sev3_ci_pp", [np.nan])[0]
    if ds == "imagenet":
        tag = "confirmed (<= +0.7 pp)" if g <= 0.7 else "corrected (> +0.7 pp)"
        return f"expected <= +0.7 pp at clean parity: {tag}, gain {g:+.2f} pp at K = {p['K']}", parity_pos
    if g > 2 and lo > 0:
        return (f"in-place removal of the fragile tail is free on CUB: K = {p['K']} "
                f"(clean {p['clean_delta_pp']:+.2f} pp), sev-3 gain {g:+.2f} pp, CI lower {lo:+.2f}"), parity_pos
    if g < 1:
        return (f"gain at clean parity {g:+.2f} pp < +1 pp: the in-place gain is paid for in clean "
                f"accuracy (see trade-off curve)"), parity_pos
    return (f"between the two rules: gain {g:+.2f} pp at clean parity K = {p['K']} "
            f"(CI lower {lo:+.2f}); neither 'free' (> +2 pp, CI > 0) nor '< +1 pp'"), parity_pos


def main():
    out, md = {}, ["# Fine-K zero-out sweep: summary", "",
                   "Zero-out = deployed concept layer, scaler and head; pruned standardized inputs set to 0 "
                   "(DCBM softmax over the full bank). d_k = keep the K lowest-d_k concepts (deterministic). "
                   "Random = mean of three draws (min-max in the CSV). Top-1 %, clean test split / severity-3 mean "
                   "over ten corruptions; gains in pp vs the deployed model (= K_full row). CI = paired per-image "
                   "bootstrap, 2,000 resamples, 95 %.", ""]
    repro_md = ["## Reproduction checks", "",
                "| dataset | family | rows checked | max abs diff (all compared accuracies) | pass (identical correct counts) |",
                "|---|---|---|---|---|"]
    table_md = ["## Crossing table (d_k arm)", "",
                "| dataset | family | K_full | deployed clean / sev-3 | K (0.5 pp) | clean Δ / sev-3 gain [CI] | "
                "K (1 pp) | gain [CI] | K (2 pp) | gain [CI] | argmax sev-3 K | gain [CI] / clean Δ | "
                "parity window (clean ≥ dep − 0.5, sev-3 > dep) |", "|" + "---|" * 13]
    rand_md = ["## Random arm (control, mean of three draws, coarse grid)", "",
               "| dataset | family | K (0.5 pp) | clean Δ / sev-3 gain | K (1 pp) | gain | K (2 pp) | gain | "
               "argmax sev-3 K | gain / clean Δ | parity window |", "|" + "---|" * 11]
    blocks = []
    for ds in ("cub", "imagenet"):
        for fam in CFG["datasets"][ds]["families"]:
            csv = RES / f"{ds}_{fam}_zero_out_sweep.csv"
            if not csv.exists():
                print(f"[summ] missing {csv.name}")
                continue
            df = pd.read_csv(csv, float_precision="round_trip")
            K_full = int(df.K_full.iloc[0])
            dep = df[(df.arm == "dk") & (df.K == K_full)].iloc[0]
            rep = repro_cub(df, fam) if ds == "cub" else repro_imagenet(df, fam)
            mx = max(r["max_abs_diff_50cells"] for r in rep) if rep else np.nan
            N = int(np.load(RES / f"{ds}_{fam}_dk_correct.npz")["N"])
            ok_rep = bool(mx * N < 0.5 / len(CORR))          # same correct-image count in every compared cell
            repro_md.append(f"| {DSN[ds]} | {NAME[fam]} | {len(rep)} | {mx:.2e} | {'yes' if ok_rep else 'NO'} |")
            dk = df[(df.arm == "dk") & (df.K < K_full)].sort_values("K").reset_index(drop=True)
            rd = (df[(df.arm == "rand") & (df.K < K_full)].groupby("K").mean(numeric_only=True)
                  .reset_index().sort_values("K").reset_index(drop=True))
            a_dk, a_rd = analyse(dk, dep, K_full), analyse(rd, dep, K_full)
            Ks, ok = load_correct(ds, fam)
            j0 = int(np.where(Ks == K_full)[0][0])
            assert abs(ok["clean"][j0].mean() - dep.clean) < 1e-12           # per-image file == CSV
            for key in [f"parity_{t}" for t in CFG["parity_pp"]] + ["argmax_sev3"]:
                if a_dk.get(key):
                    a_dk[key]["ci"] = paired_ci(Ks, ok, a_dk[key]["K"], K_full)
            v, pos = verdict(ds, fam, a_dk)
            out[f"{ds}/{fam}"] = {"K_full": K_full, "deployed": {"clean": 100 * dep.clean, "sev3": 100 * dep.corrupt_sev3,
                                                                 "all_sev": 100 * dep.corrupt_all_sev},
                                  "dk": a_dk, "rand": a_rd, "verdict": v, "clean_parity_with_positive_gain": pos,
                                  "repro": rep, "repro_max_abs_diff": mx}

            def cell(p, ci=True):
                if p is None:
                    return "none", "–"
                s = f"{p['clean_delta_pp']:+.2f} / {p['sev3_gain_pp']:+.2f}"
                if ci and "ci" in p:
                    lo, hi = p["ci"]["sev3_ci_pp"]
                    s += f" [{lo:+.2f}, {hi:+.2f}]"
                return f"{p['K']} ({100 * p['keep_frac']:.0f} %)", s

            def gain(p, ci=True):
                if p is None:
                    return "none", "–"
                s = f"{p['sev3_gain_pp']:+.2f}"
                if ci and "ci" in p:
                    lo, hi = p["ci"]["sev3_ci_pp"]
                    s += f" [{lo:+.2f}, {hi:+.2f}]"
                return f"{p['K']}", s

            k05, c05 = cell(a_dk["parity_0.5"])
            k1, g1 = gain(a_dk["parity_1.0"])
            k2, g2 = gain(a_dk["parity_2.0"])
            am = a_dk["argmax_sev3"]
            lo, hi = am["ci"]["sev3_ci_pp"]
            win = ", ".join(a_dk["window"]["runs"]) or "none"
            table_md.append(f"| {DSN[ds]} | {NAME[fam]} | {K_full} | {100 * dep.clean:.2f} / {100 * dep.corrupt_sev3:.2f} | "
                            f"{k05} | {c05} | {k1} | {g1} | {k2} | {g2} | {am['K']} | "
                            f"{am['sev3_gain_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] / {am['clean_delta_pp']:+.2f} | {win} |")
            rk05, rc05 = cell(a_rd["parity_0.5"], False)
            rk1, rg1 = gain(a_rd["parity_1.0"], False)
            rk2, rg2 = gain(a_rd["parity_2.0"], False)
            ram = a_rd["argmax_sev3"]
            rwin = ", ".join(a_rd["window"]["runs"]) or "none"
            rand_md.append(f"| {DSN[ds]} | {NAME[fam]} | {rk05} | {rc05} | {rk1} | {rg1} | {rk2} | {rg2} | "
                           f"{ram['K']} | {ram['sev3_gain_pp']:+.2f} / {ram['clean_delta_pp']:+.2f} | {rwin} |")
            # per-corruption block
            b = [f"### {DSN[ds]} {NAME[fam]}", "", f"Verdict: {v}.",
                 f"Clean-parity K (< K_full, 0.5 pp) with positive sev-3 gain exists: {'yes' if pos else 'no'}.", ""]
            p = a_dk["parity_0.5"]
            if p is not None:
                b += [f"Per-corruption sev-3 at K = {p['K']} (0.5 pp parity) vs deployed:", "",
                      "| corruption | deployed | zero-out d_k | Δ pp |", "|---|---|---|---|"]
                for c in CORR:
                    dv = 100 * dep[f"{c}_s{HS}"]
                    b.append(f"| {c} | {dv:.2f} | {p['per_corr_s3'][c]:.2f} | {p['per_corr_s3'][c] - dv:+.2f} |")
                ci = p["ci"]
                b += ["", f"Paired bootstrap at K = {p['K']}: sev-3 gain {ci['sev3_gain_pp']:+.2f} pp "
                          f"[{ci['sev3_ci_pp'][0]:+.2f}, {ci['sev3_ci_pp'][1]:+.2f}], clean Δ {ci['clean_delta_pp']:+.2f} pp "
                          f"[{ci['clean_ci_pp'][0]:+.2f}, {ci['clean_ci_pp'][1]:+.2f}].", ""]
            blocks += b
    md += table_md + ["", "K (tol) = smallest K < K_full whose clean accuracy is at least deployed − tol; "
                          "the row gives clean Δ / sev-3 gain at that K. Window = grid K values with clean ≥ deployed − 0.5 pp "
                          "and sev-3 > deployed.", ""]
    md += rand_md + [""] + repro_md + ["", "## Per dataset × family", ""] + blocks
    (HERE / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    (HERE / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

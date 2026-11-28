#!/usr/bin/env python
"""Aggregate Part 1 (ImageNet, via aggregate_imagenet.py) + Part 2 (CUB retrain runs).

CUB outputs (results/cub/):
  gate.csv              deployed vs full-bank retrain clean per family/seed
  over_k.csv            deployed / full / dk / dkd / rand (3-seed mean+std) per K, clean + sev-3 mean
  transfer_per_corr.csv per (family, K, held-out c): acc on c (sev 3) of deployed, full, loco_c, dkd, dk, rand
  transfer.csv          10-corruption means + paired image bootstrap CIs (seed-averaged correctness)
summary.json collects both parts. Version 1, 2026-10-30.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

import aggregate_imagenet

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
CORRS = CFG["corruptions"]
SEV = CFG["headline_severity"]
DEPLOYED_SEED = {"dcbm": 0, "lfcbm": 2, "pcbm": 2}      # seed of the deployed head (xfamily config)


def load_runs(ds, fam):
    runs = {}
    for p in sorted((HERE / "results" / ds / fam / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        npz = np.load(p.with_suffix("").as_posix() + ".correct.npz")
        n = int(npz["n"])
        r["correct"] = {k: np.unpackbits(npz[k])[:n].astype(bool) for k in npz.files if k != "n"}
        runs[(r["arm"], r["seed"])] = r
    return runs


def load_deployed(ds, fam):
    d = json.loads((HERE / "results" / ds / fam / "deployed.json").read_text())
    npz = np.load(HERE / "results" / ds / fam / "deployed.correct.npz")
    n = int(npz["n"])
    d["correct"] = {k: np.unpackbits(npz[k])[:n].astype(bool) for k in npz.files if k != "n"}
    return d


def ks_with_controls(fc, runs):
    """ks + every ks_dense K whose control arms (dkd + all ten LOCO arms) exist for all seeds.
    2026-11-20: CUB LF-CBM K*=206 got dkd/LOCO controls (cells_cub_lfcbm206.txt); dense K without
    controls (dk/rand only) stay out of these tables, so other families' rows are unchanged."""
    full = lambda a: all((a, s) in runs for s in CFG["seeds"])  # noqa: E731
    dense = [K for K in fc.get("ks_dense", []) if full(f"dkd{K}") and all(full(f"loco_{c}_{K}") for c in CORRS)]
    return sorted(set(fc["ks"]) | set(dense))


def seed_mean(runs, arm, key):
    v = [runs[(arm, s)]["cells"][key] if key != "sev3" else runs[(arm, s)]["corrupt_sev3"]
         for s in CFG["seeds"] if (arm, s) in runs]
    return (100 * np.mean(v), 100 * np.std(v, ddof=1) if len(v) > 1 else np.nan, len(v)) if v else (np.nan, np.nan, 0)


def seed_avg_correct(runs, arm, cell):
    v = [runs[(arm, s)]["correct"][cell] for s in CFG["seeds"] if (arm, s) in runs]
    return np.mean(v, axis=0) if len(v) == len(CFG["seeds"]) else None


def boot_ci(diff_per_image: np.ndarray, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    N = len(diff_per_image)
    bs = [diff_per_image[rng.integers(0, N, N)].mean() for _ in range(n)]
    return 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def cub_family(ds, fam):
    fc = CFG["datasets"][ds]["families"][fam]
    runs, dep = load_runs(ds, fam), load_deployed(ds, fam)
    if not runs:
        return None
    gate = {"family": fam, "deployed_clean": 100 * dep["cells"]["clean"],
            "deployed_sev3": 100 * dep["corrupt_by_sev"][str(SEV)] if str(SEV) in dep["corrupt_by_sev"] else 100 * dep["corrupt_by_sev"][SEV]}
    for s in CFG["seeds"]:
        if ("full", s) in runs:
            gate[f"full_s{s}_clean"] = 100 * runs[("full", s)]["clean"]
    m, sd, n = seed_mean(runs, "full", "clean")
    gate.update(full_clean_mean=m, full_clean_std=sd, full_sev3_mean=seed_mean(runs, "full", "sev3")[0],
                deployed_seed=DEPLOYED_SEED[fam])
    ds_key = f"full_s{DEPLOYED_SEED[fam]}_clean"
    gate["gap_same_seed_pp"] = gate.get(ds_key, np.nan) - gate["deployed_clean"]
    gate["gap_mean_pp"] = m - gate["deployed_clean"]
    gate["pass"] = bool(abs(gate["gap_same_seed_pp"]) <= CFG["gate_pp"] or abs(gate["gap_mean_pp"]) <= CFG["gate_pp"])

    overk, tpc, tr = [], [], []
    dep_cell = lambda c: 100 * dep["cells"][f"{c}_s{SEV}"]
    for K in ks_with_controls(fc, runs):
        row = {"family": fam, "K": K, "frac": K / fc["K_full"], "deployed_clean": gate["deployed_clean"],
               "deployed_sev3": gate["deployed_sev3"],
               "full_clean": m, "full_sev3": gate["full_sev3_mean"]}
        for a in ("dk", "dkd", "rand"):
            for key in ("clean", "sev3"):
                mm, ss, nn = seed_mean(runs, f"{a}{K}", key)
                row[f"{a}_{key}"], row[f"{a}_{key}_std"], row[f"{a}_n"] = mm, ss, nn
        overk.append(row)
        # transfer: per held-out corruption c
        for c in CORRS:
            cell = f"{c}_s{SEV}"
            r = {"family": fam, "K": K, "corruption": c, "deployed": dep_cell(c),
                 "deployed_clean": gate["deployed_clean"]}
            for name, arm in (("full", "full"), ("loco", f"loco_{c}_{K}"), ("dkd", f"dkd{K}"),
                              ("dk", f"dk{K}"), ("rand", f"rand{K}")):
                mm, ss, nn = seed_mean(runs, arm, cell)
                r[name], r[name + "_std"], r[name + "_n"] = mm, ss, nn
                r[name + "_clean"] = seed_mean(runs, arm, "clean")[0]
                r[name + "_loss"] = r[name + "_clean"] - mm
            r["deployed_loss"] = r["deployed_clean"] - r["deployed"]
            tpc.append(r)
        # 10-corruption mean + paired bootstrap on seed-averaged per-image correctness
        t = pd.DataFrame([x for x in tpc if x["K"] == K])
        out = {"family": fam, "K": K, "n_loco_cells": int(t["loco_n"].sum())}
        for name in ("deployed", "full", "loco", "dkd", "dk", "rand"):
            out[name] = t[name].mean()
            out[name + "_loss"] = t[name + "_loss"].mean()
        stacks = {}
        ok = True
        for name in ("loco", "dkd", "rand", "full", "dk"):
            per_c = [seed_avg_correct(runs, f"loco_{c}_{K}" if name == "loco" else
                                      ("full" if name == "full" else f"{name}{K}"), f"{c}_s{SEV}")
                     for c in CORRS]
            if any(p is None for p in per_c):
                ok = False
                break
            stacks[name] = np.mean(per_c, axis=0)            # per-image mean over the 10 held-out cells
        if ok:
            stacks["deployed"] = np.mean([dep["correct"][f"{c}_s{SEV}"] for c in CORRS], axis=0)
            for a, b in (("loco", "deployed"), ("loco", "full"), ("loco", "rand"), ("loco", "dkd"), ("loco", "dk")):
                d = stacks[a] - stacks[b]
                lo, hi = boot_ci(d, CFG["bootstrap"]["n"], CFG["bootstrap"]["seed"])
                out[f"{a}_minus_{b}"] = 100 * d.mean()
                out[f"{a}_minus_{b}_ci"] = [lo, hi]
            out["loco_gt_deployed_of10"] = int((t["loco"] > t["deployed"]).sum())
            out["loco_gt_rand_of10"] = int((t["loco"] > t["rand"]).sum())
            out["loco_ge_dkd_of10"] = int((t["loco"] >= t["dkd"]).sum())
            out["lossdiff_loco_vs_deployed"] = out["loco_loss"] - out["deployed_loss"]
            out["lossdiff_loco_vs_rand"] = out["loco_loss"] - out["rand_loss"]
        tr.append(out)
    # rank agreement (train-pool LOCO vs train-pool all-cell vs test-pool all-cell)
    z = np.load(HERE / "results" / ds / fam / "dk_grids.npz")
    dk, dkd = z["dk_test"].mean(axis=(1, 2)), z["dk_train"].mean(axis=(1, 2))
    rk = {"rho_dkd_vs_dk": float(spearmanr(dkd, dk)[0])}
    rl = [spearmanr(z["dk_train"][:, [j for j in range(len(CORRS)) if j != i]].mean(axis=(1, 2)), dkd)[0]
          for i in range(len(CORRS))]
    rt = [spearmanr(z["dk_train"][:, [j for j in range(len(CORRS)) if j != i]].mean(axis=(1, 2)), dk)[0]
          for i in range(len(CORRS))]
    rk.update(rho_loco_vs_dkd_mean=float(np.mean(rl)), rho_loco_vs_dkd_min=float(np.min(rl)),
              rho_loco_vs_dk_mean=float(np.mean(rt)), rho_loco_vs_dk_min=float(np.min(rt)))
    return gate, overk, tpc, tr, rk


def main():
    aggregate_imagenet.main()
    imn = json.loads((HERE / "results/imagenet/loco_transfer_summary.json").read_text())
    G, O, T, TR, RK = [], [], [], [], {}
    for fam in CFG["datasets"]["cub"]["families"]:
        try:
            res = cub_family("cub", fam)
        except FileNotFoundError as e:
            print(f"[cub/{fam}] missing: {e}")
            continue
        if res is None:
            continue
        g, o, t, tr, rk = res
        G.append(g); O += o; T += t; TR += tr; RK[fam] = rk
    out = HERE / "results/cub"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    for name, rows in (("gate", G), ("over_k", O), ("transfer_per_corr", T), ("transfer", TR)):
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== CUB {name}"); print(df.round(2).to_string(index=False) if name != "transfer_per_corr" else df.shape)
    print(json.dumps(RK, indent=1))
    (HERE / "summary.json").write_text(json.dumps(
        {"imagenet": imn, "cub": {"gate": G, "over_k": O, "transfer": TR, "rank_agreement": RK}},
        indent=1, default=float))


if __name__ == "__main__":
    main()

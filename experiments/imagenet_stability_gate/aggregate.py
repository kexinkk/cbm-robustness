#!/usr/bin/env python
"""Aggregate stability-gate results into summary.md + summary.json. Version 1, 2026-10-30.

    python experiments/imagenet_stability_gate/aggregate.py [--dataset imagenet]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
pp = lambda x: f"{100 * x:.2f}"
ci = lambda c: f"[{100 * c[0]:+.2f}, {100 * c[1]:+.2f}]"


def ref_rows(cfg, ds, fam):
    p = ROOT / cfg["references"].format(ds=ds, fam=fam)
    if not p.exists():
        return {}, None
    d = json.loads(p.read_text())
    out = {}
    for m, name in [("b0", "stock (recovery file)"), ("restd", "ReStd"), ("lpr", "LPR")]:
        pc = d["per_cell"][m]
        out[name] = {"clean": d["clean"][m], "sev3_mean": float(np.mean([v for k, v in pc.items() if k.endswith("_s3")])),
                     "all_sev_mean": float(np.mean(list(pc.values()))),
                     "all_ci95_delta": d["ci95"][m].get("delta_vs_stock")}
    return out, str(p.relative_to(ROOT))


def family_block(cfg, ds, fam):
    rd = HERE / "results" / f"{ds}_{fam}"
    rows, js = [], {"dataset": ds, "family": fam}
    A = rd / "soft_weighting.json"
    stock = None
    curve = []
    if A.exists():
        a = json.loads(A.read_text())
        V, sel = a["variants"], a["selection"]
        stock = V["stock"]
        rows.append(("stock (deployed)", stock, ""))
        nperm = cfg["arm_a"]["n_perm"]
        for lab, key in [("A @ tau chosen on corrupted sev-3 train pool", sel["best_on_corrupt_pool"]),
                         ("A @ tau chosen on clean val", sel["best_on_clean_val"])]:
            if key == "identity":
                rows.append((f"{lab} = identity", stock, ""))
                continue
            rows.append((f"{lab} ({key})", V[key], ""))
            pv = [V[f"perm{p}_{key}"] for p in range(nperm)]
            rows.append((f"  permuted d_k control, same tau (mean of {nperm})",
                         {k: float(np.mean([x[k] for x in pv])) for k in ("clean", "sev3_mean", "all_sev_mean",
                                                                         "d_sev3_vs_stock", "d_clean_vs_stock")},
                         f"perm range sev3 {pp(min(x['sev3_mean'] for x in pv))}-{pp(max(x['sev3_mean'] for x in pv))}"))
        best_test = max((k for k in V if k.startswith("tau=")), key=lambda k: V[k]["sev3_mean"])
        js["arm_a"] = {"selection": sel, "best_tau_on_test_sev3 (oracle, not a selection)": best_test,
                       "dk_median": a["dk_median"], "K": a["K"]}
        for key in ["identity"] + [f"tau={t:.4g}" for t in sel["taus"]]:
            v = V["stock"] if key == "identity" else V[key]
            pm = None if key == "identity" else float(np.mean([V[f"perm{p}_{key}"]["sev3_mean"] for p in range(nperm)]))
            pmc = None if key == "identity" else float(np.mean([V[f"perm{p}_{key}"]["clean"] for p in range(nperm)]))
            curve.append({"tau": key, "pool_corrupt": sel["acc_corrupt_pool"][key], "val_clean": sel["acc_clean_val"][key],
                          "test_clean": v["clean"], "test_sev3": v["sev3_mean"], "test_all": v["all_sev_mean"],
                          "d_sev3": v["d_sev3_vs_stock"], "d_sev3_ci95": v["d_sev3_ci95"],
                          "perm_test_clean": pmc, "perm_test_sev3": pm})
        js["arm_a"]["curve"] = curve
    for var, lab in [("gate", "B gate (init d_k)"), ("gate_rand", "B gate, random init (permuted w)"),
                     ("gate_const", "B gate, flat init (mean w, no d_k)"), ("gate_scalar", "B scalar gate (1 param)"),
                     ("gate_bias", "B2 gate + bias (init d_k)")]:
        fs = sorted(rd.glob(f"gate_{var}_seed[0-9].json"))
        if not fs:
            continue
        rs = [json.loads(f.read_text()) for f in fs]
        if stock is None:
            stock = rs[0]["stock"]; rows.insert(0, ("stock (deployed)", stock, ""))
        R = [r["result"] for r in rs]
        m = {k: float(np.mean([x[k] for x in R])) for k in ("clean", "sev3_mean", "all_sev_mean",
                                                            "d_sev3_vs_stock", "d_clean_vs_stock")}
        m["d_sev3_ci95"], m["d_clean_ci95"] = R[0]["d_sev3_ci95"], R[0]["d_clean_ci95"]
        sd = float(np.std([x["sev3_mean"] for x in R]))
        rho = np.mean([r["fit"]["spearman_w_vs_dk"] for r in rs])
        rows.append((f"{lab}, {len(R)} seeds", m,
                     f"sev3 sd {pp(sd)}; CI = seed {rs[0]['seed']}; rho(w,d_k) {rho:+.2f}; "
                     f"w mean {np.mean([r['fit']['w_mean'] for r in rs]):.3f}; init {rs[0]['init_from']}"))
        js[var] = {"seeds": [r["seed"] for r in rs], "mean": m, "sev3_sd": sd,
                   "per_seed": [{"seed": r["seed"], **{k: r["result"][k] for k in ("clean", "sev3_mean", "all_sev_mean",
                                 "d_sev3_vs_stock", "d_sev3_ci95", "d_clean_vs_stock", "d_clean_ci95")},
                                 "fit": {k: v for k, v in r["fit"].items() if k != "history"}} for r in rs]}
    refs, rsrc = ref_rows(cfg, ds, fam)
    for name, v in refs.items():
        if name.startswith("stock"):
            js["stock_check_vs_recovery_file"] = v
            continue
        s = stock or {"clean": refs["stock (recovery file)"]["clean"],
                      "sev3_mean": refs["stock (recovery file)"]["sev3_mean"],
                      "all_sev_mean": refs["stock (recovery file)"]["all_sev_mean"]}
        v = {**v, "d_sev3_vs_stock": v["sev3_mean"] - s["sev3_mean"], "d_clean_vs_stock": v["clean"] - s["clean"]}
        rows.append((f"{name} (reference)", v, f"all-sev delta CI {ci(v['all_ci95_delta'])}" if v.get("all_ci95_delta") else ""))
    js["references_file"] = rsrc
    js["rows"] = [{"row": r[0], **{k: x for k, x in r[1].items() if k != "cells"}, "note": r[2]} for r in rows]
    loco = sorted(rd.glob("gate_loco_seed*.json"))
    lines = [f"### {ds} / {fam}", "",
             "| row | clean | sev-3 mean | all-sev mean | Δ sev-3 vs deployed [95% CI] | Δ clean [95% CI] | note |",
             "|---|---|---|---|---|---|---|"]
    for name, v, note in rows:
        d3 = f"{100 * v['d_sev3_vs_stock']:+.2f}" + (f" {ci(v['d_sev3_ci95'])}" if "d_sev3_ci95" in v else "")
        dc = f"{100 * v['d_clean_vs_stock']:+.2f}" + (f" {ci(v['d_clean_ci95'])}" if "d_clean_ci95" in v else "")
        lines.append(f"| {name} | {pp(v['clean'])} | {pp(v['sev3_mean'])} | {pp(v['all_sev_mean'])} | {d3} | {dc} | {note} |")
    if rsrc:
        lines.append(f"\nReStd / LPR read from `{rsrc}` (Δ sev-3 computed against this run's deployed numbers; "
                     "that file only carries an all-severity CI).")
    if curve:
        lines += ["", f"Arm-A τ curve (w = exp(-(d_k/median)/τ)); selection on corrupted pool -> "
                      f"{js['arm_a']['selection']['best_on_corrupt_pool']}, on clean val -> "
                      f"{js['arm_a']['selection']['best_on_clean_val']}", "",
                  "| τ | pool corrupt acc | clean val acc | test clean | test sev-3 | Δ sev-3 [CI] | test all-sev | perm clean | perm sev-3 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for c in curve:
            lines.append(f"| {c['tau']} | {pp(c['pool_corrupt'])} | {pp(c['val_clean'])} | {pp(c['test_clean'])} | "
                         f"{pp(c['test_sev3'])} | {100 * c['d_sev3']:+.2f} {ci(c['d_sev3_ci95'])} | {pp(c['test_all'])} | "
                         f"{'' if c['perm_test_clean'] is None else pp(c['perm_test_clean'])} | "
                         f"{'' if c['perm_test_sev3'] is None else pp(c['perm_test_sev3'])} |")
    if loco:
        L = json.loads(loco[0].read_text())
        js["loco"] = {c: {k: v for k, v in r.items() if k != "fit"} for c, r in L["per_heldout"].items()}
        full = js.get("gate", {}).get("per_seed", [{}])[0]
        g0 = json.loads((rd / "gate_gate_seed0.json").read_text())["result"]["cells"] if (rd / "gate_gate_seed0.json").exists() else {}
        lines += ["", "B3 leave-one-corruption-out (gate, seed 0): sev-3 accuracy on the held-out type", "",
                  "| held-out | deployed | LOCO gate | full-pool gate (seed 0) | LOCO clean |", "|---|---|---|---|---|"]
        for c, r in L["per_heldout"].items():
            lines.append(f"| {c} | {pp(r['stock_sev3'])} | {pp(r['held_out_sev3'])} | "
                         f"{pp(g0[f'{c}_s3']) if g0 else ''} | {pp(r['clean'])} |")
        ms = np.mean([r["stock_sev3"] for r in L["per_heldout"].values()])
        ml = np.mean([r["held_out_sev3"] for r in L["per_heldout"].values()])
        lines.append(f"| mean | {pp(ms)} | {pp(ml)} | {pp(np.mean([g0[f'{c}_s3'] for c in L['per_heldout']])) if g0 else ''} | |")
    return lines, js


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="*", default=["imagenet", "cub"])
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    md = ["# Stability gate on the deployed model: summary", "",
          "Supported only if an arm beats the deployed model on corrupted accuracy at <= 0.5 pp clean cost "
          "AND beats its permuted / random-init control. Accuracies in %, Δ in pp; CIs = 1,000 paired bootstrap "
          "draws over test images.", ""]
    out = {}
    for ds in args.dataset:
        for fam in ("dcbm", "lfcbm", "pcbm"):
            if not (HERE / "results" / f"{ds}_{fam}").exists():
                continue
            l, j = family_block(cfg, ds, fam)
            md += l + [""]
            out[f"{ds}_{fam}"] = j
    (HERE / "summary.md").write_text("\n".join(md))
    (HERE / "summary.json").write_text(json.dumps(out, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()

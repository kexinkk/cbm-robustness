"""Aggregate the pseudo-label-fix diagnostic (job 6352260) → answer H1/H2.

Harvests adapt_plfix_{ensemble,zs,head}/**/summary.json and prints two tables:
  H1  per (cbm, arm, pseudo): transductive delta, inductive delta_full, the ZS
      ceiling (acc_zs_full), and gain_over_zs_full (>0 ⇒ TTA beats distillation).
  H2  robust512 vs full delta_full at matched pseudo mode (concept effect vs
      depressed-baseline headroom).

    python experiments/tta_conda_robust/aggregate_plfix.py
"""
from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load():
    rows = []
    for tag in ("plfix_ensemble", "plfix_zs", "plfix_head"):
        for p in (HERE / f"adapt_{tag}").rglob("summary.json"):
            rows.append(json.loads(p.read_text()))
    return rows


def m(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


def main():
    rows = load()
    if not rows:
        print("no plfix summaries yet"); return
    agg = defaultdict(lambda: defaultdict(list))
    for d in rows:
        k = (d["cbm"], d["arm"], d.get("pseudo_mode", "?"))
        agg[k]["stock"].append(d["acc_stock_corrupt"])
        agg[k]["adapt"].append(d["acc_adapted"])
        agg[k]["delta"].append(d["delta"])
        agg[k]["stock_full"].append(d.get("acc_stock_corrupt_full"))
        agg[k]["adapt_full"].append(d.get("acc_adapted_full"))
        agg[k]["delta_full"].append(d.get("delta_full"))
        agg[k]["zs_full"].append(d.get("acc_zs_full"))
        agg[k]["gain_zs"].append(d.get("gain_over_zs_full"))
        agg[k]["fzs"].append(d.get("pseudo_label_diag", {}).get("frac_from_zs"))
        agg[k]["fzs_raw"].append(d.get("pseudo_label_diag", {}).get("frac_from_zs_raw"))
        agg[k]["acc_pseudo"].append(d.get("pseudo_label_diag", {}).get("acc_pseudo"))
    n_corr = max(len(v["delta"]) for v in agg.values())

    print(f"\n=== H1: recovery vs the CLIP-ZS ceiling (n≈{n_corr} corr, seed 0, inductive 50k) ===")
    print(f"{'cbm':9} {'arm':9} {'pseudo':9} {'stockF':>7} {'adaptF':>7} {'zsF':>7} "
          f"{'dltF':>7} {'gain>zs':>8} {'p_acc':>6} {'fzs':>5} {'fzsRaw':>6}")
    for k in sorted(agg):
        a = agg[k]
        print(f"{k[0]:9} {k[1]:9} {k[2]:9} {m(a['stock_full']):7.3f} {m(a['adapt_full']):7.3f} "
              f"{m(a['zs_full']):7.3f} {m(a['delta_full']):+7.3f} {m(a['gain_zs']):+8.3f} "
              f"{m(a['acc_pseudo']):6.3f} {m(a['fzs']):5.2f} {m(a['fzs_raw']):6.2f}")

    print(f"\n=== H2: robust512 vs full delta_full at matched pseudo mode ===")
    print(f"{'cbm':9} {'pseudo':9} {'robust_dltF':>12} {'full_dltF':>10} {'robust-full':>12}")
    for cbm in sorted({k[0] for k in agg}):
        for mode in ("ensemble", "zs", "head"):
            r = agg.get((cbm, "robust512", mode)); f = agg.get((cbm, "full", mode))
            if not r or not f:
                continue
            rd, fd = m(r["delta_full"]), m(f["delta_full"])
            print(f"{cbm:9} {mode:9} {rd:+12.3f} {fd:+10.3f} {rd-fd:+12.3f}")

    print("\nreads: gain>zs > 0 ⇒ TTA beats ZS distillation (H1 supported); "
          "fzs≪fzsRaw ⇒ routing fix engaged; H2 gap persists at matched mode ⇒ concept effect.")


if __name__ == "__main__":
    main()

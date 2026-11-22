#!/usr/bin/env python
"""Step-0 effect table: 5 ds × {cfm, laion_lp} × fix × {head, restd} × {clean, mean-corrupted}.

Reads <ds>/<fam>[__sfix-<fix>]/summary.json; metric = AUC (binary) else top-1 acc
(+ bal_acc for binary). Seed mean ± range over available seeds (ImageNet cfm = released
probe, single). Writes scaler_fix_table.csv + prints a markdown table.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DS = ["cifar10", "imagenet", "cub", "derm7pt", "skincon"]
FIXES = ["none", "zero_dead", "drop_rare5", "floor10"]


def main() -> None:
    rows = []
    for ds in DS:
        for fam in ("cfm", "laion_lp"):
            for fix in FIXES:
                p = HERE / ds / (fam if fix == "none" else f"{fam}__sfix-{fix}") / "summary.json"
                if not p.exists():
                    continue
                s = json.loads(p.read_text())
                C = s["n_classes"]
                mets = ["auc", "bal_acc"] if C == 2 else ["acc"]
                r = {"dataset": ds, "family": fam, "fix": fix, "l2": (s.get("l2_selection") or {}).get("l2"),
                     "n_dropped": (s.get("scaler_fix") or {}).get("n_dropped")}
                for kind in ("head", "restd"):
                    ms = [m for m in s["per_model"] if m.startswith(kind + "_seed")]
                    for m in mets:
                        for split, key in (("clean", "clean"), ("mC", "mean_corrupt")):
                            v = [s["per_model"][x][key][m] for x in ms]
                            r[f"{kind}_{split}_{m}"] = sum(v) / len(v)
                            r[f"{kind}_{split}_{m}_range"] = max(v) - min(v)
                rows.append(r)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "scaler_fix_table.csv", index=False)
    for ds in DS:
        sub = df[df.dataset == ds]
        m = "auc" if f"head_clean_auc" in sub and sub["head_clean_auc"].notna().any() else "acc"
        print(f"\n### {ds} ({m}; seed-mean, [seed range])")
        print("| family | fix | λ | dropped | head clean | head mC | ReStd clean | ReStd mC |")
        print("|---|---|---|---|---|---|---|---|")
        for _, r in sub.iterrows():
            f = lambda k: f"{r[k]:.4f} [{r[k+'_range']:.3f}]"
            print(f"| {r.family} | {r.fix} | {r.l2} | {r.n_dropped} | {f(f'head_clean_{m}')} | {f(f'head_mC_{m}')} "
                  f"| {f(f'restd_clean_{m}')} | {f(f'restd_mC_{m}')} |")
            if m == "auc":
                print(f"|  | bal_acc | | | {r.head_clean_bal_acc:.4f} | {r.head_mC_bal_acc:.4f} | "
                      f"{r.restd_clean_bal_acc:.4f} | {r.restd_mC_bal_acc:.4f} |")


if __name__ == "__main__":
    main()

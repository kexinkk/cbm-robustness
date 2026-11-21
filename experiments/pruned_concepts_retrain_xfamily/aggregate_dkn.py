#!/usr/bin/env python
"""E17 aggregate: scale-normalized d_k (dkn) vs raw d_k vs random vs own full vs deployed.

Reads results/<ds>/<fam>/{runs/*.json + .correct.npz, deployed.*, dkn_meta.json} through
aggregate_six.local (existing dk / rand / full / dkd / loco rows are reused, not rerun).
Outputs (new files only): results/dkn/{rank_corr,over_k,loco}.csv, results/dkn/summary_dkn.json,
figures/<ds>_dkn_vs_dk.pdf. CIs = paired image bootstrap (2,000) on per-image sev-3 correctness
averaged over seeds and the 10 sev-3 cells. Version 1, 2026-11-01; v2 2026-11-08 adds ImageNet SALF-CBM (J2).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import aggregate_six as A

HERE = Path(__file__).resolve().parent
FAMS = {"cub": ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"], "imagenet": ["cfm", "salfcbm"]}
GATE_FAIL = {("cub", "slcbm"), ("imagenet", "cfm")}       # summary.md §6: compare to own full retrain
CORRS, SEV, SEEDS = A.CORRS, A.SEV, A.SEEDS


def rank_rows():
    rows = []
    for ds, fams in FAMS.items():
        for fam in fams:
            p = HERE / "results" / ds / fam / "dkn_meta.json"
            if not p.exists():
                continue
            m = json.loads(p.read_text())
            r = {"dataset": ds, "family": A.NAMES[fam], **{k: v for k, v in m.items() if k != "topk"}}
            for K, t in m["topk"].items():
                r[f"overlap_dkn_dk_K{K}"] = t["overlap_dkn_dk"]
                r[f"medstd_ratio_dkn_K{K}"] = t["median_std_dkn_keep"] / t["median_std_all"]
                r[f"medstd_ratio_dk_K{K}"] = t["median_std_dk_keep"] / t["median_std_all"]
            rows.append(r)
    return rows


def ci_diff(D, a, b):
    sa, sb = A.stack(D["runs"], a), (A.stack(D["runs"], b) if b != "deployed" else
                                     np.mean([D["dep"]["correct"][k] for k in A.S3], axis=0))
    if sa is None or sb is None:
        return None, None
    return 100 * float((sa - sb).mean()), A.boot(sa - sb)


def over_k(ds, fam, D):
    rows = []
    for K in D["ks"]:
        r = {"dataset": ds, "family": A.NAMES[fam], "K": K, "K_full": D["K_full"], "frac": K / D["K_full"],
             "deployed_sev3": A.sev3(D["dep"]), "deployed_clean": 100 * D["dep"]["clean"],
             "full_sev3": A.arm_mean(D["runs"], "full")[0], "full_clean": A.arm_mean(D["runs"], "full", "clean")[0],
             "reference": "own full" if (ds, fam) in GATE_FAIL else "deployed (gate pass)"}
        for a in ("dkn", "dk", "rand"):
            r[f"{a}_sev3"], r[f"{a}_sev3_std"], r[f"{a}_n"] = A.arm_mean(D["runs"], f"{a}{K}")
            r[f"{a}_clean"] = A.arm_mean(D["runs"], f"{a}{K}", "clean")[0]
        if not r["dkn_n"]:
            continue
        for b in ("rand", "dk", "full", "deployed"):
            d, ci = ci_diff(D, f"dkn{K}", b if b in ("full", "deployed") else f"{b}{K}")
            r[f"dkn_minus_{b}"], r[f"dkn_minus_{b}_ci"] = d, ci
        r["dk_minus_rand"] = r["dk_sev3"] - r["rand_sev3"]
        rows.append(r)
    return rows


def loco(ds, fam, D):
    out = []
    for K in D["ks"][-A.C6["loco_ks"]:]:
        if not all(any((f"locon_{c}_{K}", s) in D["runs"] for s in SEEDS) for c in CORRS):
            continue

        def held(prefix):
            img = [np.mean([D["runs"][(f"{prefix}_{c}_{K}", s)]["correct"][f"{c}_s{SEV}"]
                            for s in SEEDS if (f"{prefix}_{c}_{K}", s) in D["runs"]], axis=0) for c in CORRS]
            return np.mean(img, axis=0)
        ln = held("locon")
        r = {"dataset": ds, "family": A.NAMES[fam], "K": K, "locon": 100 * float(ln.mean())}
        refs = {"full": A.stack(D["runs"], "full"), "rand": A.stack(D["runs"], f"rand{K}"),
                "dknd": A.stack(D["runs"], f"dknd{K}"), "dkn": A.stack(D["runs"], f"dkn{K}"),
                "deployed": np.mean([D["dep"]["correct"][k] for k in A.S3], axis=0)}
        if all(any((f"loco_{c}_{K}", s) in D["runs"] for s in SEEDS) for c in CORRS):
            refs["loco_raw"] = held("loco")
        for name, ref in refs.items():
            if ref is None:
                continue
            r[name] = 100 * float(ref.mean())
            r[f"locon_minus_{name}"] = 100 * float((ln - ref).mean())
            r[f"locon_minus_{name}_ci"] = A.boot(ln - ref)
        out.append(r)
    return out


def figure(ds, fams, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rc = {**A.paper_rc(), "axes.grid": True, "grid.alpha": 0.3, "axes.labelsize": 11, "xtick.labelsize": 9,
          "ytick.labelsize": 9, "legend.fontsize": 8}
    with plt.rc_context(rc):
        n = len(fams)
        ncol = min(3, n)
        nrow = int(np.ceil(n / ncol))
        w = 6.0 if ncol == 3 else 3.0
        fig, axes = plt.subplots(nrow, ncol, figsize=(w, 2.0 * nrow + 0.3), sharex=True, squeeze=False)
        for ax, fam in zip(axes.flat, fams):
            D = data[fam]
            for a, ls, mk, col, lab in (("dkn", "-", "o", "C0", r"$d_k/\sigma_k$-pruned"),
                                        ("dk", "--", "^", "C1", r"$d_k$-pruned"),
                                        ("rand", ":", "s", "0.45", "random")):
                ks = [K for K in D["ks"] if A.arm_mean(D["runs"], f"{a}{K}")[2]]
                if not ks:
                    continue
                x = np.array(ks) / D["K_full"]
                m = np.array([A.arm_mean(D["runs"], f"{a}{K}")[0] for K in ks])
                s = np.nan_to_num(np.array([A.arm_mean(D["runs"], f"{a}{K}")[1] for K in ks]))
                ax.plot(x, m, ls=ls, marker=mk, ms=3, color=col, lw=1.2, label=lab)
                ax.fill_between(x, m - s, m + s, color=col, alpha=0.12, lw=0)
            ax.axhline(A.arm_mean(D["runs"], "full")[0], color="k", lw=0.9, ls="-.", label="own full retrain")
            ax.axhline(A.sev3(D["dep"]), color="C3", lw=0.9, ls=(0, (1, 1)), label="deployed")
            tag = A.NAMES[fam] + (" (gate fail)" if (ds, fam) in GATE_FAIL else "")
            ax.set_title(tag, fontsize=9)
            ax.set_xlim(0, 1.0)
        for ax in axes.flat[n:]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel(r"$K / K_{\mathrm{full}}$")
        for ax in axes[:, 0]:
            ax.set_ylabel("sev-3 acc. (\\%)" if rc.get("text.usetex") else "sev-3 acc. (%)")
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3 if ncol == 3 else 2, bbox_to_anchor=(0.5, -0.06), frameon=False)
        fig.tight_layout(rect=(0, 0.06 if ncol == 3 else 0.14, 1, 1))
        (HERE / "figures").mkdir(exist_ok=True)
        p = HERE / "figures" / f"{ds}_dkn_vs_dk.pdf"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        print(f"wrote {p}")


def main():
    R, O, L = rank_rows(), [], []
    for ds, fams in FAMS.items():
        data = {}
        for fam in fams:
            D = A.local(ds, fam)
            if D is None or not any(a.startswith("dkn") for a, _ in D["runs"]):
                print(f"[{ds}/{fam}] no dkn runs yet")
                continue
            data[fam] = D
            O += over_k(ds, fam, D)
            L += loco(ds, fam, D)
        if data:
            figure(ds, list(data), data)
    out = HERE / "results" / "dkn"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    for name, rows in (("rank_corr", R), ("over_k", O), ("loco", L)):
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")
    (out / "summary_dkn.json").write_text(json.dumps({"rank_corr": R, "over_k": O, "loco": L,
                                                      "note": "aggregate_dkn.py (E17)"}, indent=1, default=float))


if __name__ == "__main__":
    main()

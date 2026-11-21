#!/usr/bin/env python
"""Protocol comparison for pruned ImageNet banks: L2 refit / zero-out / family retrain / val-pool refit.

Builds comparison.md + comparison.json (2026-10-30). Per family (DCBM, LF-CBM, PCBM-mmL), rows =
deployed full bank, full bank, d_k@K_submitted, random@K_submitted, d_k@K_best, random@K_best;
columns = clean / corrupted (sev-3 mean over ten corruptions, top-1 %) per protocol; plus derived
rows d_k - random and d_k - deployed (corrupted, pp). Random = mean over the three random draws.

Sources
- deployed head (sev-3): the deployed-model rows of the retrain summaries.
- L2 refit: experiments/imagenet_{concept_shift_robust_set,lfcbm_genericity,pcbm_genericity}/
  *ablation_capacity_matched.csv (DCBM d_k = submitted dk_hold3 ranking; LF/PCBM d_k = dk).
- zero-out: experiments/imagenet_dk_zero_out/zero_out.csv (variant mask, all-severity d_k).
- retrain: experiments/imagenet_pruned_bank_deployed_retrain/summary.json,
  experiments/imagenet_pruned_concepts_family_retrain/summary.json.
- val-pool refit: <here>/dcbm/summary.json, <here>/family/summary.json.

Version 2, 2026-11-19: k_grid_section() appends the val-pool refit over the whole retrain K grid
(protocol_kdagger_table); the K_sub / K_best tables and their sources are unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXP = REPO / "experiments"

FAM = {  # name: (key in family summaries, K_full, K_submitted, K_best, deployed clean/corrupt %)
    "DCBM": ("dcbm", 2048, 400, 1200, (69.77, 45.13)),
    "LF-CBM": ("lfcbm", 4589, 800, 3600, (75.48, 53.20)),
    "PCBM-mmL": ("pcbm_mmL", 4589, 800, 4000, (72.04, 49.68)),
}
PROTOS = ["L2 refit (submitted)", "zero-out", "family-recipe retrain", "val-pool refit"]
ROWS = ["deployed full bank", "full bank", "d_k@K_sub", "random@K_sub", "d_k@K_best", "random@K_best"]


def pct(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else 100.0 * float(x)


def l2_refit(name, kfull, ks):
    if name == "DCBM":
        d = pd.read_csv(EXP / "imagenet_concept_shift_robust_set/ablation_capacity_matched.csv")
        d = d.rename(columns={"arm": "rank", "K_wanted": "K", "clean": "c", "corrupt": "x"})
        dk, rnd = "B_prune_dk_hold3", ["B_prune_rand0", "B_prune_rand1", "B_prune_rand2"]
    else:
        f = "lfcbm_genericity/ablation_capacity_matched.csv" if name == "LF-CBM" \
            else "pcbm_genericity/mmL_ablation_capacity_matched.csv"
        d = pd.read_csv(EXP / f"imagenet_{f}").rename(columns={"clean_acc": "c", "corrupt_acc_sev3": "x"})
        dk, rnd = "dk", ["rand0", "rand1", "rand2"]

    def get(ranks, k):
        s = d[d["rank"].isin(ranks) & (d["K"] == k)]
        return (pct(s["c"].mean()), pct(s["x"].mean())) if len(s) else (None, None)

    return {"full bank": get([dk], kfull), "d_k@K_sub": get([dk], ks[0]), "random@K_sub": get(rnd, ks[0]),
            "d_k@K_best": get([dk], ks[1]), "random@K_best": get(rnd, ks[1])}


def zero_out(key, kfull, ks):
    d = pd.read_csv(EXP / "imagenet_dk_zero_out/zero_out.csv")
    d = d[(d.variant == "mask") & (d.family == key)]

    def get(arms, k):
        s = d[d.arm.isin(arms) & (d.K == k)]
        return (pct(s.clean.mean()), pct(s.corrupt_sev3.mean())) if len(s) else (None, None)

    r = ["rand0", "rand1", "rand2"]
    return {"full bank": get(["full"], kfull), "d_k@K_sub": get(["dk"], ks[0]), "random@K_sub": get(r, ks[0]),
            "d_k@K_best": get(["dk"], ks[1]), "random@K_best": get(r, ks[1])}


def from_summary(path, key, ks):
    if not path.exists():
        return {r: (None, None) for r in ROWS[1:]}
    tab = json.loads(path.read_text())["table"]
    if key != "dcbm":
        tab = [t for t in tab if t.get("family") == key]
    by = {t["arm"]: (pct(t["clean_m"]), pct(t["corrupt_m"])) for t in tab}
    g = lambda a: by.get(a, (None, None))  # noqa: E731
    return {"full bank": g("full"), "d_k@K_sub": g(f"dk{ks[0]}"), "random@K_sub": g(f"rand{ks[0]}"),
            "d_k@K_best": g(f"dk{ks[1]}"), "random@K_best": g(f"rand{ks[1]}")}


def k_grid_section(out):
    """Version 2 (2026-11-19, protocol_kdagger_table): val-pool refit at the deployed strength over the
    whole retrain K grid (all arms in dcbm/ and family/ summary.json), next to the retrain and the
    submitted L2 refit at the same K. Appended after the K_sub / K_best tables; those are unchanged.
    Adds out[name]["k_grid"]."""
    md = ["## K grid (val-pool refit at the deployed strength, retrain K grid; added 2026-11-19)", "",
          "Corrupted top-1 % (clean in brackets); d_k − deployed and d_k − random in pp (corrupted). "
          "'–' = not run / pending.", ""]
    for name, (key, kfull, ksub, kbest, dep) in FAM.items():
        vp = HERE / ("dcbm" if key == "dcbm" else "family") / "summary.json"
        rt = EXP / ("imagenet_pruned_bank_deployed_retrain/summary.json" if key == "dcbm"
                    else "imagenet_pruned_concepts_family_retrain/summary.json")
        tabs = {}
        for lab, path in (("vp", vp), ("rt", rt)):
            tab = json.loads(path.read_text())["table"] if path.exists() else []
            if key != "dcbm":
                tab = [t for t in tab if t.get("family") == key]
            tabs[lab] = {t["arm"]: (pct(t["clean_m"]), pct(t["corrupt_m"])) for t in tab}
        ks = sorted({int(a[2:]) for a in tabs["vp"] if a.startswith("dk") and a[2:].isdigit()})
        md += [f"### {name} (deployed {dep[0]:.2f} / {dep[1]:.2f}; val-pool full bank "
               f"{f2(tabs['vp'].get('full', (None, None))[1])} [{f2(tabs['vp'].get('full', (None, None))[0])}])", "",
               "| K (K/K_full) | val-pool d_k | val-pool random | d_k − deployed (clean / corr) | d_k − random | retrain d_k | L2 C = 1 d_k |",
               "|---|---|---|---|---|---|---|"]
        grid = {}
        for K in ks:
            d, r = tabs["vp"].get(f"dk{K}", (None, None)), tabs["vp"].get(f"rand{K}", (None, None))
            rt_d = tabs["rt"].get(f"dk{K}", (None, None))
            l2 = l2_refit(name, kfull, (K, K))["d_k@K_sub"]
            dd = (None if d[0] is None else d[0] - dep[0], None if d[1] is None else d[1] - dep[1])
            dr = None if d[1] is None or r[1] is None else d[1] - r[1]
            grid[K] = {"dk": d, "rand": r, "retrain_dk": rt_d, "l2_c1_dk": l2}
            md.append(f"| {K} ({K / kfull:.2f}) | {f2(d[1])} [{f2(d[0])}] | {f2(r[1])} [{f2(r[0])}] | "
                      f"{f2(dd[0], True)} / {f2(dd[1], True)} | {f2(dr, True)} | {f2(rt_d[1])} [{f2(rt_d[0])}] | "
                      f"{f2(l2[1])} [{f2(l2[0])}] |")
        out[name]["k_grid"] = {str(K): {a: {"clean": v[0], "corrupt": v[1]} for a, v in g.items()} for K, g in grid.items()}
        md.append("")
    return md


def f2(v, sign=False):
    if v is None:
        return "–"
    return f"{v:+.2f}" if sign else f"{v:.2f}"


def main() -> None:
    out, md = {}, ["# Pruned-bank protocol comparison incl. val-pool refit (ImageNet, CLIP ViT-B/16)", "",
                   "Top-1 %, clean / corrupted (severity-3 mean over ten corruptions); 3-seed means "
                   "(random = mean over three draws). '–' = not run. Zero-out keeps the deployed head "
                   "(full bank = deployed by construction).", ""]
    for name, (key, kfull, ksub, kbest, dep) in FAM.items():
        ks = (ksub, kbest)
        P = {
            PROTOS[0]: l2_refit(name, kfull, ks),
            PROTOS[1]: zero_out(key, kfull, ks),
            PROTOS[2]: from_summary(EXP / ("imagenet_pruned_bank_deployed_retrain/summary.json" if key == "dcbm"
                                           else "imagenet_pruned_concepts_family_retrain/summary.json"), key, ks),
            PROTOS[3]: from_summary(HERE / ("dcbm" if key == "dcbm" else "family") / "summary.json", key, ks),
        }
        for p in P.values():
            p["deployed full bank"] = dep
        derived = {}
        for p, v in P.items():
            dkx, rx = v["d_k@K_sub"][1], v["random@K_sub"][1]
            bkx, brx = v["d_k@K_best"][1], v["random@K_best"][1]
            sub = lambda a, b: None if a is None or b is None else a - b  # noqa: E731
            derived[p] = {"d_k - random (corr, pp) @K_sub": sub(dkx, rx), "d_k - random (corr, pp) @K_best": sub(bkx, brx),
                          "d_k - deployed (corr, pp) @K_sub": sub(dkx, dep[1]),
                          "d_k - deployed (corr, pp) @K_best": sub(bkx, dep[1]),
                          "d_k - same-protocol full bank (corr, pp) @K_sub": sub(dkx, v["full bank"][1]),
                          "d_k - same-protocol full bank (corr, pp) @K_best": sub(bkx, v["full bank"][1])}
        out[name] = {"K_full": kfull, "K_submitted": ksub, "K_best": kbest,
                     "rows": {p: {r: {"clean": v[r][0], "corrupt": v[r][1]} for r in ROWS} for p, v in P.items()},
                     "derived": derived}
        lab = {"d_k@K_sub": f"d_k K={ksub}", "random@K_sub": f"random K={ksub}",
               "d_k@K_best": f"d_k K={kbest}", "random@K_best": f"random K={kbest}", "full bank": f"full bank K={kfull}",
               "deployed full bank": "deployed full bank"}
        md += [f"## {name} (K_submitted = {ksub}, K_best = {kbest}, K_full = {kfull})", "",
               "| | " + " | ".join(PROTOS) + " |", "|---|" + "---|" * len(PROTOS)]
        for r in ROWS:
            md.append(f"| {lab[r]} | " + " | ".join(f"{f2(P[p][r][0])} / {f2(P[p][r][1])}" for p in PROTOS) + " |")
        for dname in ["d_k - random (corr, pp) @K_sub", "d_k - random (corr, pp) @K_best",
                      "d_k - deployed (corr, pp) @K_sub", "d_k - deployed (corr, pp) @K_best",
                      "d_k - same-protocol full bank (corr, pp) @K_sub",
                      "d_k - same-protocol full bank (corr, pp) @K_best"]:
            md.append(f"| **{dname.replace(' - ', ' − ').replace(' @K_sub', f' K={ksub}').replace(' @K_best', f' K={kbest}')}** | "
                      + " | ".join(f2(derived[p][dname], sign=True) for p in PROTOS) + " |")
        md.append("")
    vp, l2 = PROTOS[3], PROTOS[0]
    g = lambda n, k: out[n]["derived"][vp][k]  # noqa: E731
    if all(g(n, "d_k - deployed (corr, pp) @K_sub") is not None for n in FAM):
        sub_dep = ", ".join(f"{n} {g(n, 'd_k - deployed (corr, pp) @K_sub'):+.2f}" for n in FAM)
        sub_own = ", ".join(f"{n} {g(n, 'd_k - same-protocol full bank (corr, pp) @K_sub'):+.2f}" for n in FAM)
        l2_own = ", ".join(f"{n} {out[n]['derived'][l2]['d_k - same-protocol full bank (corr, pp) @K_sub']:+.2f}" for n in FAM)
        best_dep = ", ".join(f"{n} {g(n, 'd_k - deployed (corr, pp) @K_best'):+.2f}" for n in FAM)
        md += ["## Reading", "",
               f"At the submitted K, the family regularizer on the same 128k pool does not bring back the small-K "
               f"margin over the deployed full bank (d_k − deployed, corrupted: {sub_dep} pp). Against its own "
               f"val-pool full bank the margin is {sub_own} pp, versus {l2_own} pp under the L2 refit. The submitted "
               f"small-K margin is therefore mostly an L2-reference artefact: the L2 full-bank head is 4.4 to 10.6 "
               f"points below deployed, and the family regularizer closes most of that gap. A small fit-regime "
               f"component remains for DCBM, where the 128k pool costs the full bank about 2 points corrupted "
               f"but costs d_k400 only 0.15 points relative to the 1.15M retrain. At K_best, d_k beats deployed under "
               f"val-pool refit as under retrain ({best_dep} pp), and d_k − random is unchanged or larger at 128k for "
               f"all three families.", ""]
    md += k_grid_section(out)
    (HERE / "comparison.json").write_text(json.dumps(out, indent=2))
    (HERE / "comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

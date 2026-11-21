#!/usr/bin/env python
"""Aggregate E20 (tuned-L2 refit, run_l2_sweep.py) into l2_sweep.md / l2_sweep.json. Version 1, 2026-11-04.

Per family and K in {K_sub, K_best}: lam (C) x arm table in the reg_sweep.md layout, the chosen C per
rule, and a comparison table with rows {deployed; L2 C = 1 submitted (
ablation_capacity_matched.csv via aggregate.py::l2_refit); L2 chosen C (a) / (b) (this sweep);
val-pool refit family penalty x1 (E7, via aggregate.py::from_summary); val-pool refit chosen strength
(E16, k_sweep_tuned.json k_curve)}. Any existing '## Reading' section of l2_sweep.md is preserved.

Version 2, 2026-11-19: k_grid_section() appends every K at the the head-protocol table tuned C (fixed over K), for the
run_l2_sweep.py --grid kdagger cells; the K_sub / K_best blocks are unchanged.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("valpool_aggregate", HERE / "aggregate.py")
AG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AG)

OUT = HERE / "l2_sweep"
# name: (dir key, E7 key, K_full, K_sub, K_best, deployed clean / corrupted %)
FAM = {"DCBM": ("dcbm", "dcbm", 2048, 400, 1200, (69.77, 45.13)),
       "LF-CBM": ("lfcbm", "lfcbm", 4589, 800, 3600, (75.48, 53.20)),
       "PCBM-mmL": ("pcbm", "pcbm_mmL", 4589, 800, 4000, (72.12, 49.72))}


def load():
    rows = []
    for p in sorted(OUT.glob("*/*/*.json")):
        r = json.loads(p.read_text())
        rows.append({k: r[k] for k in ("family", "arm", "seed", "K", "lam_tag", "lam", "C", "n_iter",
                                       "sel_a_trainpool_sev3", "sel_b_hold_clean", "clean", "corrupt_sev3")}
                    | {"converged": r["fit"]["converged"]})
    df = pd.DataFrame(rows)
    for c in ("clean", "corrupt_sev3", "sel_a_trainpool_sev3", "sel_b_hold_clean"):
        df[c] *= 100
    return df


def f(v, sign=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:+.2f}" if sign else f"{v:.2f}"


def cc(p, sign=False):
    return "–" if p is None or p[0] is None else f"{f(p[0], sign)} / {f(p[1], sign)}"


def sub(a, b):
    return None if a is None or b is None or a[0] is None or b[0] is None else (a[0] - b[0], a[1] - b[1])


# Version 2 (2026-11-19, protocol_kdagger_table): the the head-protocol table tuned C (rule (a) at K_best), fixed over K.
KD_TAGS = {"DCBM": {"full": "sa0.000193", "dk": "sa0.000193", "rand": "sa5.18e-05"},
           "LF-CBM": {"full": "sa0.00268", "dk": "sa0.00268", "rand": "sa0.00268"},
           "PCBM-mmL": {"full": "sa0.00268", "dk": "sa0.00268", "rand": "sa0.00268"}}


def k_grid_section(df, out):
    """Every K with an E20 or run_l2_sweep.py --grid kdagger cell, each arm read at the the head-protocol table tuned C
    (KD_TAGS, no re-tuning per size). Appended after the K_sub / K_best blocks, which are unchanged; adds
    out[name]["k_grid"]."""
    md = ["## K grid at the the head-protocol table tuned C (fixed over K; added 2026-11-19)", "",
          "Each arm at the C rule (a) chose at K_best (DCBM full / d_k sa0.000193 = C 0.0225, random sa5.18e-05 = "
          "C 0.0837; LF-CBM / PCBM-mmL sa0.00268 = C 0.00162 for every arm). Corrupted top-1 % [clean]; d_k − deployed "
          "clean / corrupted and d_k − random corrupted in pp. Random = mean of the draws present (n).", ""]
    if not len(df):
        return md
    for name, (key, e7key, kfull, ksub, kbest, dep) in FAM.items():
        g = df[df.family == key]
        tg = KD_TAGS[name]

        def at(arm, kind):
            s = g[(g.arm == arm) & (g.lam_tag == tg[kind])]
            return (float(s.clean.mean()), float(s.corrupt_sev3.mean()), len(s)) if len(s) else None
        fb = at("full", "full")
        ks = sorted({int(a[2:]) for a in g.arm if a.startswith("dk") and a[2:].isdigit()})
        md += [f"### {name} (deployed {dep[0]:.2f} / {dep[1]:.2f}; full bank at {tg['full']}: "
               f"{f(fb[1]) if fb else '–'} [{f(fb[0]) if fb else '–'}])", "",
               "| K (K/K_full) | d_k | random (n) | d_k − deployed | d_k − random corr | d_k − full corr |", "|---|---|---|---|---|---|"]
        out[name]["k_grid"] = {}
        for K in ks:
            d, r = at(f"dk{K}", "dk"), at(f"rand{K}", "rand")
            md.append(f"| {K} ({K / kfull:.2f}) | {f(d[1]) if d else '–'} [{f(d[0]) if d else '–'}] | "
                      f"{f(r[1]) if r else '–'} [{f(r[0]) if r else '–'}] ({r[2] if r else 0}) | "
                      f"{f(d[0] - dep[0], True) if d else '–'} / {f(d[1] - dep[1], True) if d else '–'} | "
                      f"{f(d[1] - r[1], True) if d and r else '–'} | {f(d[1] - fb[1], True) if d and fb else '–'} |")
            out[name]["k_grid"][K] = {"dk": d, "rand": r, "full": fb, "tags": tg}
        md.append("")
    return md


def main():
    df = load()
    kst = json.loads((HERE / "k_sweep_tuned.json").read_text())
    md = ["# E20: tuned-L2 refit of pruned banks (ImageNet, CLIP ViT-B/16)", "",
          "Multinomial logistic head, uniform L2 (loss = mean CE + lam ||W||^2, lam = 1 / (2 C n_fit)), full-batch "
          "L-BFGS on GPU (cap 2,000 iterations, stop at loss change < 1e-6), on the kept columns of the registered "
          "deployed concept layer standardized with clean-train statistics (DCBM: softmax over the kept concepts). "
          "Fit on 90 % of the 128k val pool (E7 split). Top-1 %, clean (full 50k test) / corrupted (sev-3 mean over "
          "ten corruptions, full 50k). Random = mean of three draws (E7 keep_ids); full and d_k = one fit (convex, "
          "seed 0). Rows marked SA = the uniform-ridge lam selected in `imagenet_shift_aware_head` (clean hold / "
          "sev-3 pool). Selection (a) = sev-3 accuracy on the corrupted ImageNet TRAIN pool (50 img/class x ten "
          "corruptions; disjoint from fit pool and test); (b) = clean accuracy on the 10 % val-pool hold slice. "
          "Test is never used for selection.", ""]
    out = {}
    nc = df[~df.converged.astype(bool)] if len(df) else df
    for name, (key, e7key, kfull, ksub, kbest, dep) in FAM.items():
        g = df[df.family == key]
        out[name] = {"deployed": dep, "K": {}}
        md += [f"## {name} (K_sub = {ksub}, K_best = {kbest}, K_full = {kfull}; deployed head {dep[0]:.2f} / {dep[1]:.2f})", ""]
        if not len(g):
            md += ["_no cells yet_", ""]
            continue
        tags = (g.drop_duplicates("lam_tag").sort_values("lam", ascending=False)[["lam_tag", "lam", "C"]]
                .itertuples(index=False))
        tags = list(tags)
        A = g.groupby(["arm", "lam_tag"]).agg(clean=("clean", "mean"), corr=("corrupt_sev3", "mean"),
                                             a=("sel_a_trainpool_sev3", "mean"), b=("sel_b_hold_clean", "mean"),
                                             it=("n_iter", "max"), n=("seed", "count"))
        P = lambda arm, t: (A.loc[(arm, t), "clean"], A.loc[(arm, t), "corr"]) if (arm, t) in A.index else None  # noqa: E731
        chosen = {}
        for arm in ["full"] + [f"{p}{K}" for K in (ksub, kbest) for p in ("dk", "rand")]:
            if arm in A.index.get_level_values(0):
                s = A.loc[arm]
                chosen[arm] = {"a": s["a"].idxmax(), "b": s["b"].idxmax()}
        e7 = AG.from_summary(HERE / ("dcbm" if key == "dcbm" else "family") / "summary.json", e7key, (ksub, kbest))
        sub_l2 = AG.l2_refit(name, kfull, (ksub, kbest))
        kc = {r["K"]: r for r in kst[name]["k_curve"]}
        for K, lab in ((ksub, "K_sub"), (kbest, "K_best")):
            dk, rd = f"dk{K}", f"rand{K}"
            md += [f"### {lab} = {K}: lam x arm", "",
                   "| lam (C) | full | d_k | random | d_k − deployed | d_k − random corr | d_k − full corr | sel (a) full / d_k / rand | sel (b) full / d_k / rand | max iter full / d_k / rand |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            for t in tags:
                fb, d, r = P("full", t.lam_tag), P(dk, t.lam_tag), P(rd, t.lam_tag)
                sel = lambda col: " / ".join(f(A.loc[(a, t.lam_tag), col]) if (a, t.lam_tag) in A.index else "–"  # noqa: E731
                                             for a in ("full", dk, rd))
                its = " / ".join(str(int(A.loc[(a, t.lam_tag), "it"])) if (a, t.lam_tag) in A.index else "–"
                                 for a in ("full", dk, rd))
                lab_t = f"{t.lam:.2e} (C {t.C:.3g})" + (" SA" if t.lam_tag.startswith("sa") else "")
                dd = sub(d, dep)
                md.append(f"| {lab_t} | {cc(fb)} | {cc(d)} | {cc(r)} | {f(dd[0], True) if dd else '–'} / "
                          f"**{f(dd[1], True) if dd else '–'}** | {f(sub(d, r)[1], True) if sub(d, r) else '–'} | "
                          f"{f(sub(d, fb)[1], True) if sub(d, fb) else '–'} | {sel('a')} | {sel('b')} | {its} |")
            ch = {a: chosen.get(a) for a in ("full", dk, rd)}
            md += ["", "Chosen lam, rule (a) / (b): " + "; ".join(
                f"{a} {c['a']} / {c['b']}" for a, c in ch.items() if c), ""]
            # comparison
            pick = lambda arm, rule: P(arm, chosen[arm][rule]) if arm in chosen else None  # noqa: E731
            e16 = kc.get(K)
            e16row = None if e16 is None else {
                "full": (e16["full"]["clean"], e16["full"]["corrupt"]),
                "dk": (e16["dk"]["clean"], e16["dk"]["corrupt"]),
                "rand": (e16["rand"]["clean"], e16["rand"]["corrupt"]), "mult": e16["mult_a"]}
            rows = {
                "deployed head": {"full": dep, "dk": None, "rand": None},
                "L2 C = 1 (submitted, sklearn, full val pool)": {
                    "full": sub_l2["full bank"], "dk": sub_l2[f"d_k@{lab}"], "rand": sub_l2[f"random@{lab}"]},
                "L2 C = 1 (this sweep, 90 % val pool)": {"full": P("full", "C1"), "dk": P(dk, "C1"), "rand": P(rd, "C1")},
                "L2 chosen lam (a)": {"full": pick("full", "a"), "dk": pick(dk, "a"), "rand": pick(rd, "a")},
                "L2 chosen lam (b)": {"full": pick("full", "b"), "dk": pick(dk, "b"), "rand": pick(rd, "b")},
                "val-pool refit, family penalty x1 (E7)": {
                    "full": e7["full bank"], "dk": e7[f"d_k@{lab}"], "rand": e7[f"random@{lab}"]},
                f"val-pool refit, chosen strength (E16, x{e16row['mult'] if e16row else '?'})": (
                    {k: e16row[k] for k in ("full", "dk", "rand")} if e16row else {"full": None, "dk": None, "rand": None}),
            }
            md += [f"Comparison at {lab} = {K} (clean / corrupted; derived in pp):", "",
                   "| protocol | full bank | d_k | random | d_k − deployed | d_k − same-protocol full | d_k − random | full − deployed |",
                   "|---|---|---|---|---|---|---|---|"]
            for pr, v in rows.items():
                md.append(f"| {pr} | {cc(v['full'])} | {cc(v['dk'])} | {cc(v['rand'])} | {cc(sub(v['dk'], dep), True)} | "
                          f"{cc(sub(v['dk'], v['full']), True)} | {cc(sub(v['dk'], v['rand']), True)} | "
                          f"{cc(sub(v['full'], dep), True) if pr != 'deployed head' else ''} |")
            md.append("")
            out[name]["K"][K] = {"chosen": ch, "rows": rows}
    md += [f"Fits not converged at 2,000 iterations: {len(nc)} of {len(df)}"
           + (": " + ", ".join(sorted({f'{r.family}/{r.arm}/{r.lam_tag}' for r in nc.itertuples()})) if len(nc) else "")
           + ".", ""]
    md += k_grid_section(df, out)
    old = (HERE / "l2_sweep.md").read_text() if (HERE / "l2_sweep.md").exists() else ""
    if "## Reading" in old:
        md += [old[old.index("## Reading"):].rstrip(), ""]
    (HERE / "l2_sweep.md").write_text("\n".join(md) + "\n")
    (HERE / "l2_sweep.json").write_text(json.dumps(out, indent=1, default=lambda o: float(o) if o is not None else None))
    print("\n".join(md))


if __name__ == "__main__":
    main()

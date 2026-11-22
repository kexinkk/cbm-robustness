#!/usr/bin/env python
"""Sanity checks + summary.md from <ds>/<model>.json (added 2026-11-11). Login-node safe (json only).

Checks: full-test AUROC per cell vs concept_auc.json (exact, z_probe) and concept_auc_matched.json (matched);
F per cell vs concept_topk_stability/<ds>/<fam>_explanation_detail.json flip_rate; n_clean_correct vs n_pop and
vs clean top-1 x n_test of gt_explanation_loss/<ds>/<fam>.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DSS = ["cub", "skincon", "derm7pt"]
FAMS = ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"]
NAME = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "cfm": "CFM", "salfcbm": "SALF-CBM", "slcbm": "SL-CBM"}
DSN = {"cub": "CUB", "skincon": "SkinCon", "derm7pt": "Derm7pt"}
SEV = 3


def load(p):
    return json.loads(Path(p).read_text())


def f(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def checks():
    L, worst = [], {}
    for ds in DSS:
        key = "auc_class" if ds == "cub" else "auc"
        for fam in FAMS + ["z_probe"]:
            d = load(HERE / ds / f"{fam}.json")
            c = d["cells"]
            refs = []
            if fam == "z_probe":
                refs.append(("full", load(EXP / f"{ds}_failure_analysis/z_probe/concept_auc.json")))
            else:
                refs.append(("matched_full", load(EXP / f"{ds}_failure_analysis/{fam}/concept_auc_matched.json")))
                if fam in ("pcbm", "slcbm"):
                    refs.append(("exact_full", load(EXP / f"{ds}_failure_analysis/{fam}/concept_auc.json")))
            for v, ref in refs:
                dif = max(abs(c[g][v]["auc"] - ref["cells"][g][key]) for g in c)
                worst[(ds, fam, v)] = dif
                L.append(f"| {DSN[ds]} | {fam} | AUROC full test ({v}) vs {'concept_auc_matched' if 'matched' in v else 'concept_auc'}.json | {dif:.2e} |")
            if fam != "z_probe":
                det = load(EXP / f"concept_topk_stability/{ds}/{fam}_explanation_detail.json")
                dif = max(abs(c[g]["F"] - det["cells"][g]["flip_rate"]) for g in c if g != "clean")
                worst[(ds, fam, "F")] = dif
                gt = load(EXP / f"gt_explanation_loss/{ds}/{fam}.json")
                L.append(f"| {DSN[ds]} | {fam} | F vs explanation_detail flip_rate; n_cc {d['n_clean_correct']} vs n_pop "
                         f"{det['n_pop']} vs top-1 x n {gt['clean_top1'] * gt['n_test']:.1f} | {dif:.2e} |")
    return L, worst


def main():
    L = ["# Concept loss on the clean-correct images: summary", "",
         "Population = test images the deployed "
         "model classifies correctly on clean input (z-probe: full test split and the PCBM / SL-CBM clean-correct images). "
         f"Severity {SEV} = mean over the ten corruptions; L_C per cell, then averaged. "
         "CUB labels: Koh class-level; skin: SL-CBM training labels (primary).", ""]
    L += [f"## Severity {SEV}: exact concepts (PCBM, SL-CBM)", "",
          "| dataset | model | n_cc / n_test | F | L_C exact (cc) | L_C matched (cc) | AUROC cl / sev3 (cc) | "
          "AUROC cl / sev3 (full) | L_C exact (full) | AUROC cl / sev3 old concept_auc.json | dropped concepts (exact / matched) |",
          "|" + "---|" * 11]
    for ds in DSS:
        key = "auc_class" if ds == "cub" else "auc"
        for fam in ("pcbm", "slcbm"):
            d = load(HERE / ds / f"{fam}.json")
            s = d["per_severity"][f"sev{SEV}"]
            old = load(EXP / f"{ds}_failure_analysis/{fam}/concept_auc.json")["cells"]
            old3 = np.mean([old[g][key] for g in old if g.endswith(f"_s{SEV}")])
            L.append(f"| {DSN[ds]} | {NAME[fam]} | {d['n_clean_correct']} / {d['n_test']} | {f(s['F'])} | "
                     f"{f(s['exact_pop']['L_C'])} | {f(s['matched_pop']['L_C'])} | "
                     f"{f(s['exact_pop']['auc_clean'])} / {f(s['exact_pop']['auc_corr'])} | "
                     f"{f(s['exact_full']['auc_clean'])} / {f(s['exact_full']['auc_corr'])} | {f(s['exact_full']['L_C'])} | "
                     f"{f(old['clean'][key])} / {f(old3)} | "
                     f"{d['n_dropped_concepts']['exact_pop']} / {d['n_dropped_concepts']['matched_pop']} |")
    L += ["", f"## Severity {SEV}: matched concepts, all six models", "",
          "| dataset | model | n_cc | F | L_C matched (cc) | AUROC cl / sev3 (cc) | L_C matched (full) | AUROC cl / sev3 (full) | n matched | dropped |",
          "|" + "---|" * 10]
    for ds in DSS:
        for fam in FAMS:
            d = load(HERE / ds / f"{fam}.json")
            s = d["per_severity"][f"sev{SEV}"]
            L.append(f"| {DSN[ds]} | {NAME[fam]} | {d['n_clean_correct']} | {f(s['F'])} | {f(s['matched_pop']['L_C'])} | "
                     f"{f(s['matched_pop']['auc_clean'])} / {f(s['matched_pop']['auc_corr'])} | {f(s['matched_full']['L_C'])} | "
                     f"{f(s['matched_full']['auc_clean'])} / {f(s['matched_full']['auc_corr'])} | {d['matched']['n_matched']} | "
                     f"{d['n_dropped_concepts']['matched_pop']} |")
    L += ["", "## z-probe (concept probe on z): L_C per severity (AUROC clean / corrupted in brackets)", "",
          "| dataset | population | n | sev 1 | sev 3 | sev 5 | dropped |", "|---|---|---|---|---|---|---|"]
    for ds in DSS:
        d = load(HERE / ds / "z_probe.json")
        for v in d["variants"]:
            r = d["per_severity"]
            L.append(f"| {DSN[ds]} | {v} | {d['cells']['clean'][v]['n']} | " + " | ".join(
                f"{f(r[f'sev{s}'][v]['L_C'])} ({f(r[f'sev{s}'][v]['auc_clean'])} / {f(r[f'sev{s}'][v]['auc_corr'])})"
                for s in (1, 3, 5)) + f" | {d['n_dropped_concepts'][v]} |")
    L += ["", "## Severity 1 / 3 / 5 (figure data): F, L_C exact (cc), L_C matched (cc)", "",
          "| dataset | model | F s1/s3/s5 | L_C exact s1/s3/s5 | L_C matched s1/s3/s5 |", "|---|---|---|---|---|"]
    for ds in DSS:
        for fam in FAMS:
            d = load(HERE / ds / f"{fam}.json")
            r = d["per_severity"]
            ex = " / ".join(f(r[f"sev{s}"]["exact_pop"]["L_C"]) for s in (1, 3, 5)) if "exact_pop" in d["variants"] else "n/a"
            L.append(f"| {DSN[ds]} | {NAME[fam]} | " + " / ".join(f(r[f"sev{s}"]["F"]) for s in (1, 3, 5)) + f" | {ex} | "
                     + " / ".join(f(r[f"sev{s}"]["matched_pop"]["L_C"]) for s in (1, 3, 5)) + " |")
    cl, worst = checks()
    L += ["", "## Sanity checks (max |Δ| over the 51 cells)", "", "| dataset | model | check | max abs diff |",
          "|---|---|---|---|"] + cl
    (HERE / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("\nworst:", max(worst.items(), key=lambda kv: kv[1]))


if __name__ == "__main__":
    main()

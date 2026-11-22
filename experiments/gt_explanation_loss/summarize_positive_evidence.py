#!/usr/bin/env python
"""positive_evidence/summary.md from positive_evidence/<ds>/<fam>.json (added 2026-11-11).
Login-node safe (json only). Side by side with the unrestricted run (<ds>/<fam>.json)."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PE = HERE / "positive_evidence"
DSS = ["cub", "skincon", "derm7pt"]
FAMS = ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"]
NAME = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "cfm": "CFM", "salfcbm": "SALF-CBM", "slcbm": "SL-CBM"}
DSN = {"cub": "CUB", "skincon": "SkinCon", "derm7pt": "Derm7pt"}
SEV = 3


def load(root, ds, fam):
    return json.loads((root / ds / f"{fam}.json").read_text())


def f(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def main():
    L = ["# Positive-evidence GT explanation check: summary", "",
         "Same runner and definitions as `../summary.md` "
         "with one change: E(x) = top-k of φ^ŷ among concepts with positive standardized activation ã_k > 0 (fewer than k "
         "qualify -> the qualifying ones; S and precision averaged over |E|; |E| = 0 -> undefined, excluded). "
         f"Severity {SEV} = mean over the ten corruptions.", ""]
    L += [f"## Exact-match precision |E∩G|/|E| (PCBM, SL-CBM), severity {SEV}", "",
          "| dataset | model | k | clean | sev 3 | random E\\|G\\|/K | random over ã>0 pool | unrestricted clean / sev 3 | "
          "share \\|E\\|<k clean / sev 3 | mean \\|E\\| clean |", "|" + "---|" * 10]
    chk = []
    for ds in DSS:
        for fam in ("pcbm", "slcbm"):
            d, o = load(PE, ds, fam), load(HERE, ds, fam)
            s, so, pe = d["per_severity"][f"sev{SEV}"], o["per_severity"][f"sev{SEV}"], d["positive_evidence"]
            L.append(f"| {DSN[ds]} | {NAME[fam]} | {d['topk']} | {f(s['exact_precision_clean'])} | {f(s['exact_precision_corr'])} | "
                     f"{f(pe['random_rate_K'])} | {f(pe['random_rate_positive_pool'])} | "
                     f"{f(so['exact_precision_clean'])} / {f(so['exact_precision_corr'])} | "
                     f"{f(pe['clean_share_lt_k'])} / {f(s['share_lt_k_corr'])} | {f(pe['clean_mean_E'], 2)} |")
    L += ["", "## Clean gate, all 18 rows (E Ŝ_cl, bootstrap 95 % CI over images, 1000 resamples; pass = lower bound > 0)", "",
          "| dataset | model | K | k | share \\|E\\|<k | n \\|E\\|=0 | Ŝ_cl | CI | pass | unrestricted Ŝ_cl / pass | "
          "Ŝ_co sev3 | L_E^GT sev3 | Ŝ_cl photo / pass |", "|" + "---|" * 13]
    for ds in DSS:
        for fam in FAMS:
            d, o = load(PE, ds, fam), load(HERE, ds, fam)
            g, go, s, pe = d["clean_gate"], o["clean_gate"], d["per_severity"][f"sev{SEV}"], d["positive_evidence"]
            L.append(f"| {DSN[ds]} | {NAME[fam]} | {d['K']} | {d['topk']} | {f(pe['clean_share_lt_k'])} | {pe['clean_n_empty_E']} | "
                     f"{f(g['S_hat_mean'])} | [{f(g['ci95'][0])}, {f(g['ci95'][1])}] | {'pass' if g['pass'] else 'FAIL'} | "
                     f"{f(go['S_hat_mean'])} / {'pass' if go['pass'] else 'FAIL'} | {f(s['S_hat_corr'])} | {f(s['L_E'])} | "
                     f"{f(g['photo']['S_hat_mean'])} / {'pass' if g['photo']['pass'] else 'FAIL'} |")
            # prediction side must be identical to the unrestricted run
            chk.append(max(abs(d["cells"][c]["F_acc"] - o["cells"][c]["F_acc"]) for c in d["cells"]))
            chk.append(abs(d["A_clean"] - o["A_clean"]))
    L += ["", f"Check: max |Δ| of A_clean / per-cell F_acc vs the unrestricted run = {max(chk):.2e} (prediction side unchanged)."]
    (PE / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

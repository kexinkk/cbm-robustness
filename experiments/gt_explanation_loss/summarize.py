#!/usr/bin/env python
"""summary.md + lossplane_gt.pdf (draft) from <ds>/<fam>.json (added 2026-11-11). Login-node safe (json only)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
FAMS = ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"]
NAME = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "cfm": "CFM", "salfcbm": "SALF-CBM", "slcbm": "SL-CBM"}
DSN = {"cub": "CUB", "skincon": "SkinCon", "derm7pt": "Derm7pt", "imagenet": "ImageNet"}
SEV = CFG["headline_severity"]


def load(ds, fam):
    p = HERE / ds / f"{fam}.json"
    return json.loads(p.read_text()) if p.exists() else None


def f(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def main():
    L = ["# GT-anchored explanation loss: summary (draft, not for the thesis)", "",
         "Full test split, predicted-class explanation, "
         "plain-name CLIP ViT-B/16 text. Values at severity 3 are means over the 10 corruptions. "
         "A = top-1 (CUB, ImageNet) or AUROC of the margin logit (skin).", ""]
    L += [f"## Severity {SEV}", "",
          "| dataset | model | K | k | n | n_empty_G | S_cl | S_rand | Ŝ_cl | Ŝ_co | L_E^GT | L_E^GT/Ŝ_cl | share improved | "
          "F_acc | raw drop | old F | Ŝ L_E (photo) |", "|" + "---|" * 17]
    for ds in CFG["datasets"]:
        for fam in FAMS:
            d = load(ds, fam)
            if d is None:
                L.append(f"| {DSN[ds]} | {NAME[fam]} | missing |"); continue
            s = d["per_severity"][f"sev{SEV}"]
            L.append(f"| {DSN[ds]} | {NAME[fam]} | {d['K']} | {d['topk']} | {d['n_expl']} | {d['n_empty_G']} | "
                     f"{f(d['clean']['S'])} | {f(d['clean']['S_rand'])} | {f(s['S_hat_clean'])} | {f(s['S_hat_corr'])} | "
                     f"{f(s['L_E'])} | {f(s['L_E_rel'], 2)} | {f(s['share_improved'])} | {f(s['F_acc'])} | "
                     f"{f(s['raw_drop'])} | {f(s['old_F'])} | {f(s['photo']['L_E'])} |")
    L += ["", "## Clean gate (E Ŝ_cl, bootstrap 95 % CI over images, 1000 resamples; pass = lower bound > 0)", "",
          "| dataset | model | Ŝ_cl | CI | pass | Ŝ_cl photo | CI photo | pass photo |", "|" + "---|" * 8]
    for ds in CFG["datasets"]:
        for fam in FAMS:
            d = load(ds, fam)
            if d is None:
                continue
            g = d["clean_gate"]
            L.append(f"| {DSN[ds]} | {NAME[fam]} | {f(g['S_hat_mean'])} | [{f(g['ci95'][0])}, {f(g['ci95'][1])}] | "
                     f"{'pass' if g['pass'] else 'FAIL'} | {f(g['photo']['S_hat_mean'])} | "
                     f"[{f(g['photo']['ci95'][0])}, {f(g['photo']['ci95'][1])}] | {'pass' if g['photo']['pass'] else 'FAIL'} |")
    L += ["", f"## Exact-match precision |E∩G|/k (PCBM, SL-CBM), severity {SEV}", "",
          "| dataset | model | clean | corrupted | Ŝ_cl | Ŝ_co |", "|---|---|---|---|---|---|"]
    for ds in CFG["datasets"]:
        for fam in ("pcbm", "slcbm"):
            d = load(ds, fam)
            if d is None:
                continue
            s = d["per_severity"][f"sev{SEV}"]
            L.append(f"| {DSN[ds]} | {NAME[fam]} | {f(s['exact_precision_clean'])} | {f(s['exact_precision_corr'])} | "
                     f"{f(s['S_hat_clean'])} | {f(s['S_hat_corr'])} |")
    L += ["", f"## L_E^GT split by outcome group, severity {SEV} (n summed over corruptions; Δ = Ŝ_cl − Ŝ_co, "
          "count-weighted; contribution = mean over corruptions of Σ_group Δ / n)", "",
          "| dataset | model | cc→cc n | Δ | ctr | cc→w n | Δ | ctr | w→cc n | Δ | ctr | w→w n | Δ | ctr |", "|" + "---|" * 14]
    for ds in CFG["datasets"]:
        for fam in FAMS:
            d = load(ds, fam)
            if d is None:
                continue
            g = d["per_severity"][f"sev{SEV}"]["groups"]
            row = " | ".join(f"{g[k]['n']} | {f(g[k]['delta_mean'])} | {f(g[k]['contribution'])}"
                             for k in ("cl_correct_co_correct", "cl_correct_co_wrong", "cl_wrong_co_correct",
                                       "cl_wrong_co_wrong"))
            L.append(f"| {DSN[ds]} | {NAME[fam]} | {row} |")
    L += ["", "## Rescued share (clean-wrong → corrupted-right, share of the test split; argmax decisions)", "",
          "| dataset | " + " | ".join(NAME[x] for x in FAMS) + " |", "|" + "---|" * 7]
    for sev in (SEV, "all"):
        for ds in list(CFG["datasets"]) + list(CFG["rescue_only"]):
            vals = []
            for fam in FAMS:
                d = load(ds, fam)
                if d is None:
                    vals.append("n/a"); continue
                if sev == "all":
                    v = sum(c["rescued_share"] for c in d["cells"].values()) / len(d["cells"])
                else:
                    v = d["per_severity"][f"sev{sev}"]["rescued_share"]
                vals.append(f(v))
            L.append(f"| {DSN[ds]} (sev {sev}) | " + " | ".join(vals) + " |")
    L += ["", "## Name sources", ""]
    for ds in CFG["datasets"]:
        for fam in FAMS:
            d = load(ds, fam)
            if d is not None:
                L.append(f"- {DSN[ds]} / {NAME[fam]}: {d['name_source']}")
    (HERE / "summary.md").write_text("\n".join(L) + "\n")

    # draft loss plane: x = F_acc, y = L_E^GT / E Ŝ_cl; sev 1/3/5
    fig, ax = plt.subplots(figsize=(6, 5))
    col = {"cub": "C0", "skincon": "C1", "derm7pt": "C2"}
    mk = {"dcbm": "o", "lfcbm": "s", "pcbm": "^", "cfm": "D", "salfcbm": "v", "slcbm": "P"}
    for ds in CFG["datasets"]:
        for fam in FAMS:
            d = load(ds, fam)
            if d is None:
                continue
            pts = [(d["per_severity"][f"sev{s}"]["F_acc"], d["per_severity"][f"sev{s}"]["L_E_rel"]) for s in (1, 3, 5)]
            ax.plot(*zip(*pts), color=col[ds], lw=0.6, alpha=0.6)
            for (x, y), s in zip(pts, (1, 3, 5)):
                ax.scatter(x, y, color=col[ds], marker=mk[fam], s=12 + 10 * s, alpha=0.4 + 0.12 * s,
                           edgecolor="k" if not d["clean_gate"]["pass"] else "none", lw=0.8)
    lim = ax.get_xlim() + ax.get_ylim()
    lo, hi = min(lim), max(lim)
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.6)
    for ds, c in col.items():
        ax.scatter([], [], color=c, label=DSN[ds])
    for fam, m in mk.items():
        ax.scatter([], [], color="gray", marker=m, label=NAME[fam])
    ax.legend(fontsize=7, ncol=2)
    ax.set_xlabel("F_acc = (A_cl − A_co)/(A_cl − A_chance)")
    ax.set_ylabel("L_E^GT / E Ŝ_cl")
    ax.set_title("draft: sev 1/3/5 (size), black edge = clean gate fails", fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "lossplane_gt.pdf")
    print("\n".join(L))


if __name__ == "__main__":
    main()

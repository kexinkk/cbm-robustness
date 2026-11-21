#!/usr/bin/env python
"""Figures for the fine-K zero-out sweep. Version 1, 2026-11-19.

figures/<fam>_zero_out_sweep.pdf (+ _zoom.pdf, K >= 0.5 K_full), fam in dcbm / lfcbm / pcbm:
  rows CUB / ImageNet, columns clean / severity-3 mean, absolute K (top axis K / K_full);
  d_k solid, random dashed with the min-max band over the three draws, deployed dotted,
  marker = smallest K whose clean accuracy is within 0.5 pp of deployed (summary.json).
figures/all_zero_out_sweep.pdf (+ _zoom.pdf): same grid, x = K / K_full, one colour per family.
Paper rc as imagenet_pruned_bank_deployed_retrain/paper_figures.py::paper_rc.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
RES, OUT = HERE / "results", HERE / "figures"
FAMS = {"dcbm": {"cub": "dcbm", "imagenet": "dcbm"}, "lfcbm": {"cub": "lfcbm", "imagenet": "lfcbm"},
        "pcbm": {"cub": "pcbm", "imagenet": "pcbm_mmL"}}
LABEL = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM"}
COLOR = {"dcbm": "#1b6ca8", "lfcbm": "#c1121f", "pcbm": "#2a9d8f"}   # FAMCOL (paper_figures.py)
DSN = {"cub": "CUB", "imagenet": "ImageNet"}


def paper_rc():
    """= imagenet_pruned_bank_deployed_retrain/paper_figures.py::paper_rc."""
    return {"text.usetex": True, "font.family": "serif",
            "text.latex.preamble": r"\usepackage{lmodern}\usepackage{amsmath}\usepackage{amssymb}",
            "axes.grid": False, "font.size": 11, "axes.labelsize": 11,
            "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8, "figure.dpi": 120}


def load(ds, fam):
    df = pd.read_csv(RES / f"{ds}_{fam}_zero_out_sweep.csv")
    K_full = int(df.K_full.iloc[0])
    dep = df[(df.arm == "dk") & (df.K == K_full)].iloc[0]
    dk = df[df.arm == "dk"].sort_values("K")
    g = df[df.arm == "rand"].groupby("K")
    rd = pd.DataFrame({m: g[m].mean() for m in ("clean", "corrupt_sev3")})
    for m in ("clean", "corrupt_sev3"):
        rd[m + "_lo"], rd[m + "_hi"] = g[m].min(), g[m].max()
    return dk, rd.reset_index(), dep, K_full


def panel(ax, dk, rd, dep, K_full, metric, col, xfrac, zoom, cross):
    sx = (1.0 / K_full) if xfrac else 1.0
    lo = 0.5 * K_full if zoom else 0
    d, r = dk[dk.K >= lo], rd[rd.K >= lo]
    ax.plot(d.K * sx, 100 * d[metric], "-", color=col, lw=1.4)
    ax.plot(r.K * sx, 100 * r[metric], "--", color=col, lw=1.0, alpha=0.8)
    ax.fill_between(r.K * sx, 100 * r[metric + "_lo"], 100 * r[metric + "_hi"], color=col, alpha=0.12, lw=0)
    ax.axhline(100 * dep[metric], ls=":", color=col, lw=1.1)
    if cross is not None:
        row = dk[dk.K == cross].iloc[0]
        ax.plot([cross * sx], [100 * row[metric]], "o", ms=4, mfc="white", mec=col, mew=1.2, zorder=5)
    if zoom:
        ys = pd.concat([100 * d[metric], 100 * r[metric + "_lo"], pd.Series([100 * dep[metric]])])
        pad = 0.05 * (ys.max() - ys.min())
        ax.set_ylim(ys.min() - pad, ys.max() + pad)


def cross_K(summ, ds, fam):
    p = summ.get(f"{ds}/{fam}", {}).get("dk", {}).get("parity_0.5")
    return None if p is None else p["K"]


def per_family(fam, summ, zoom):
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.6))
    for i, ds in enumerate(("cub", "imagenet")):
        f = FAMS[fam][ds]
        dk, rd, dep, K_full = load(ds, f)
        for j, m in enumerate(("clean", "corrupt_sev3")):
            ax = axes[i, j]
            panel(ax, dk, rd, dep, K_full, m, COLOR[fam], False, zoom, cross_K(summ, ds, f))
            sec = ax.secondary_xaxis("top", functions=(lambda k, K=K_full: k / K, lambda q, K=K_full: q * K))
            sec.tick_params(labelsize=7)
            if i == 0:
                sec.set_xlabel(r"$K/K_{\mathrm{full}}$", fontsize=9)
                ax.set_title("clean" if m == "clean" else "corrupted (severity 3)", fontsize=10, pad=18)
            if j == 0:
                ax.set_ylabel(f"{DSN[ds]}\ntop-1 (\\%)")
            if i == 1:
                ax.set_xlabel(r"kept concepts $K$")
    h = [Line2D([0], [0], color=COLOR[fam], lw=1.4, label=r"zero-out, lowest $d_k$"),
         Line2D([0], [0], color=COLOR[fam], lw=1.0, ls="--", label="zero-out, random (3 draws)"),
         Line2D([0], [0], color=COLOR[fam], lw=1.1, ls=":", label="deployed"),
         Line2D([0], [0], marker="o", ls="", mfc="white", mec=COLOR[fam], label=r"clean within 0.5 pp")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(LABEL[fam], fontsize=11, y=1.0)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    p = OUT / f"{fam}_zero_out_sweep{'_zoom' if zoom else ''}.pdf"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", p.relative_to(HERE))


def overview(summ, zoom):
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.6))
    for i, ds in enumerate(("cub", "imagenet")):
        for fam in FAMS:
            f = FAMS[fam][ds]
            dk, rd, dep, K_full = load(ds, f)
            for j, m in enumerate(("clean", "corrupt_sev3")):
                panel(axes[i, j], dk, rd, dep, K_full, m, COLOR[fam], True, zoom, cross_K(summ, ds, f))
        for j, m in enumerate(("clean", "corrupt_sev3")):
            ax = axes[i, j]
            if i == 0:
                ax.set_title("clean" if m == "clean" else "corrupted (severity 3)", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{DSN[ds]}\ntop-1 (\\%)")
            if i == 1:
                ax.set_xlabel(r"kept fraction $K/K_{\mathrm{full}}$")
    if zoom:   # y-range per panel over all families in the zoomed range
        for ax in axes.flat:
            ys = [y for ln in ax.get_lines() for x, y in zip(*ln.get_data()) if x >= 0.5] or [0, 1]
            pad = 0.05 * (max(ys) - min(ys))
            ax.set_ylim(min(ys) - pad, max(ys) + pad)
    h = [Line2D([0], [0], color=COLOR[f], lw=1.4, label=LABEL[f]) for f in FAMS]
    h += [Line2D([0], [0], color="0.3", lw=1.4, label=r"lowest $d_k$"),
          Line2D([0], [0], color="0.3", lw=1.0, ls="--", label="random"),
          Line2D([0], [0], color="0.3", lw=1.1, ls=":", label="deployed"),
          Line2D([0], [0], marker="o", ls="", mfc="white", mec="0.3", label="clean within 0.5 pp")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    p = OUT / f"all_zero_out_sweep{'_zoom' if zoom else ''}.pdf"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", p.relative_to(HERE))


if __name__ == "__main__":
    plt.rcParams.update(paper_rc())
    OUT.mkdir(exist_ok=True)
    summ = json.loads((HERE / "summary.json").read_text()) if (HERE / "summary.json").exists() else {}
    for zoom in (False, True):
        for fam in FAMS:
            per_family(fam, summ, zoom)
        overview(summ, zoom)

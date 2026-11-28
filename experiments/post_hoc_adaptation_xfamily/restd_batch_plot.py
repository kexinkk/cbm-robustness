#!/usr/bin/env python
"""Ch 7 figure (fig:rq4:batch, Sec. 7.4): ReStd top-1 against the batch size on ImageNet and CUB.

Data: recovery/<ds>/<fam>_restd_batch.json (restd_batch_sweep.py; severity 3, mean over the ten corruptions, 20 draws).
Style matches the Ch 5 genericity figure (paper_figures.py / cub_genericity_figure.py):
solid line per model (FAMCOL, no markers) for ReStd, dotted horizontal line in the same colour for the deployed readout,
legends inside the panels. x = size of the test batch the statistics come from (log-2 positions 8..4096), plus "all"
(statistics from the whole test split) one log-2 step to the right. Output: figures/ch7_restd_batch.pdf and a
markdown table of the means to stdout.
Version 2, 2026-11-24: y axis in percent. Nothing else changes.

    python restd_batch_plot.py
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REC = HERE / "recovery"
OUT = REPO / "figures" / "ch7_restd_batch.pdf"

DS = {"imagenet": "ImageNet", "cub": "CUB"}
FAM_ORDER = ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"]
FAM = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "cfm": "CFM", "salfcbm": "SALF-CBM", "slcbm": "SL-CBM"}
FAMCOL = {"dcbm": "#1b6ca8", "lfcbm": "#c1121f", "pcbm": "#2a9d8f", "cfm": "#e6a03c", "salfcbm": "#7b2cbf", "slcbm": "#6c757d"}
FAMMK = {"dcbm": "o", "lfcbm": "s", "pcbm": "^", "cfm": "D", "salfcbm": "v", "slcbm": "P"}
PREAMBLE = r"\usepackage{lmodern}\usepackage{amsmath}\usepackage{amssymb}"


def _latex_ok():
    try:
        with mpl.rc_context({"text.usetex": True, "font.family": "serif", "text.latex.preamble": PREAMBLE}):
            f = plt.figure(figsize=(1, 1)); f.text(0.5, 0.5, r"$d_k$ \%"); f.savefig(io.BytesIO(), format="png"); plt.close(f)
        return True
    except Exception:
        return False


def thesis_rc(grid=True):
    base = {"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
            "legend.fontsize": 8, "figure.dpi": 120, "axes.grid": grid, "grid.alpha": 0.3, "grid.linewidth": 0.5}
    if _latex_ok():
        return {"text.usetex": True, "font.family": "serif", "text.latex.preamble": PREAMBLE, **base}
    return {"font.family": "STIXGeneral", "mathtext.fontset": "stix", **base}


def load(ds, fam):
    p = REC / ds / f"{fam}_restd_batch.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    data = {(ds, f): d for ds in DS for f in FAM_ORDER if (d := load(ds, f)) is not None}
    sizes = sorted({n for d in data.values() for n in d["sizes"]})
    # markdown table of the means (goes into the App G table by hand / ch7 script)
    print("| dataset | model | deployed | " + " | ".join(str(n) for n in sizes) + " | cell |")
    print("|---|---|---|" + "---|" * (len(sizes) + 1))
    for (ds, f), d in data.items():
        m = d["mean_over_cells"]
        print(f"| {DS[ds]} | {FAM[f]} | {m['deployed']:.3f} | " +
              " | ".join(f"{m['restd_batch'][str(n)]['mean']:.3f}" if str(n) in m["restd_batch"] else "--" for n in sizes) +
              f" | {m['restd_cell']:.3f} |")

    # x = log2 of the batch size; "all" (statistics from the whole test split) one log-2 step right of the largest batch
    xs = [float(np.log2(n)) for n in sizes]
    x_cell = xs[-1] + 1.0
    ylims = {"imagenet": (0.0, 0.62), "cub": (0.0, 0.64)}
    with mpl.rc_context(thesis_rc(grid=True)):
        fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.9), sharey=False)
        for ax, ds in zip(axes, DS):
            for f in FAM_ORDER:
                d = data.get((ds, f))
                if d is None:
                    continue
                m = d["mean_over_cells"]
                y = [m["restd_batch"][str(n)]["mean"] if str(n) in m["restd_batch"] else np.nan for n in sizes]
                ax.plot(xs + [x_cell], y + [m["restd_cell"]], color=FAMCOL[f], lw=1.1, ls="-", zorder=3)
                ax.axhline(m["deployed"], color=FAMCOL[f], lw=1.1, ls=":", zorder=2)
            ax.set_xticks(xs + [x_cell])
            ax.set_xticklabels([str(n) for n in sizes] + ["all"], rotation=45, ha="right", rotation_mode="anchor")
            ax.set_xlim(xs[0] - 0.3, x_cell + 0.3)
            ax.set_ylim(*ylims[ds]); ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"${100 * v:g}$"))   # v2 percent axis
            ax.set_title(DS[ds], fontsize=10)
            ax.set_xlabel("size of test batch")
        axes[0].set_ylabel(r"top-1 acc (sev. 3) (\%)")
        present = [f for f in FAM_ORDER if any((ds, f) in data for ds in DS)]
        hm = [Line2D([0], [0], color=FAMCOL[f], lw=1.1, label=FAM[f]) for f in present]
        hs = [Line2D([0], [0], color="0.2", lw=1.1, ls="-", label="ReStd"),
              Line2D([0], [0], color="0.2", lw=1.1, ls=":", label="deployed")]
        axes[0].legend(handles=hm, loc="lower right", ncol=2, frameon=False, fontsize=8,
                       handlelength=1.2, columnspacing=0.8, handletextpad=0.3, borderaxespad=0.3)
        axes[1].legend(handles=hs, loc="lower right", frameon=False, fontsize=8, handlelength=1.6, handletextpad=0.4)
        fig.tight_layout(w_pad=1.0)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
        print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()

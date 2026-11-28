"""DCBM per-concept-shift overview (Fig. 5.1 (a)) with the legend above the three panels.

2026-11-08. Source: notebooks/2_concept_shift_robust_set.ipynb cells 2 (rc, labels, colours, texsafe),
4 (data loading) and 9 (drawing code of neurips/figs/ch5_dk_overview.pdf); same code path as
notebooks/thesis_table_figure.ipynb cell `fig:rq2:dkoverview` (dk_overview).

One change: fig.legend moves from below the panels (loc="upper center", bbox_to_anchor=(0.5, 0.04))
to above them (loc="lower center", anchored 4 pt above the highest panel title), still ncol=5
(two rows of five). The legend is placed after tight_layout, so panel sizes and positions are unchanged.

Writes only figures/ch5_dk_overview_dcbm_legend_on_top_dkd.pdf.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "imagenet_dk_disjoint_pool"   # training-pool d_k
OUT = REPO / "figures" / "ch5_dk_overview_dcbm_legend_on_top_dkd.pdf"

# ---- cell 2
CORR10 = ["motion_blur", "gaussian_noise", "jpeg_compression", "fog",
          "random_pixel_dropout", "salt_and_pepper", "sparse_random_occlusion",
          "patch_masking", "row_column_dropout", "structured_pixel_dropout"]
CORR_LABEL = {"motion_blur": "Motion Blur", "gaussian_noise": "Gaussian Noise",
    "jpeg_compression": "JPEG Compression", "fog": "Fog", "random_pixel_dropout": "Random Pixel Dropout",
    "salt_and_pepper": "Salt & Pepper", "sparse_random_occlusion": "Sparse Occlusion",
    "patch_masking": "Patch Masking", "row_column_dropout": "Row/Column Dropout",
    "structured_pixel_dropout": "Structured Dropout"}
COLORS = {c: plt.cm.tab10(i % 10) for i, c in enumerate(CORR10)}


def texsafe(s):
    s = str(s)
    if not mpl.rcParams.get("text.usetex", False):
        return s
    for a, b in [("\\", r"\textbackslash "), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"),
                 ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("^", r"\^{}"), ("~", r"\~{}")]:
        s = s.replace(a, b)
    return s


def _thesis_rc():
    base = {"axes.grid": False, "font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 10,
            "ytick.labelsize": 10, "legend.fontsize": 10, "figure.dpi": 120}
    try:
        with mpl.rc_context({"text.usetex": True, "font.family": "serif",
                             "text.latex.preamble": r"\usepackage{lmodern}"}):
            mpl.figure.Figure().text(0.5, 0.5, "x")
        return {"text.usetex": True, "font.family": "serif",
                "text.latex.preamble": r"\usepackage{lmodern}\usepackage{amssymb}", **base}
    except Exception:
        return {"text.usetex": False, "font.family": "serif",
                "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", **base}


# ---- cell 4
df = pd.read_csv(EXP / "dcbm_concept_shift_table.csv")
gz = np.load(EXP / "dcbm_shift_grids.npz", allow_pickle=True)
dk_grid = gz["dk_grid"]
FAMILIES = [str(f) for f in gz["families"]]
SEVERITIES = [int(s) for s in gz["severities"]]
dk_overall = df["d_k"].values

med, p99 = np.median(dk_overall), np.percentile(dk_overall, 99)
dam = np.nanmean(dk_grid, axis=(0, 2))
print(f"K={len(dk_overall)}  median={med:.4f}  p99={p99:.4f}  p99/median={p99 / med:.3f}")
print(f"most damaging: {FAMILIES[int(np.argmax(dam))]}  least damaging: {FAMILIES[int(np.argmin(dam))]}")
for fi, f in enumerate(FAMILIES):
    d = np.diff(np.nanmean(dk_grid[:, fi, :], axis=0))
    for i in np.where(d <= 0)[0]:
        print(f"dip: {f} severity {SEVERITIES[i]} -> {SEVERITIES[i + 1]} ({d[i]:+.5f})")

# ---- cell 9 (legend placement is the only change)
CORR_SHORT = {"motion_blur": "motion blur", "gaussian_noise": "Gauss. noise",
    "jpeg_compression": "JPEG", "fog": "fog", "random_pixel_dropout": "pixel drop",
    "salt_and_pepper": "salt & pepper", "sparse_random_occlusion": "sparse occl.",
    "patch_masking": "patch mask", "row_column_dropout": "row/col drop",
    "structured_pixel_dropout": "struct. drop"}
_full = lambda f: texsafe(CORR_LABEL.get(f, f))
_short = lambda f: texsafe(CORR_SHORT.get(f, f))

with mpl.rc_context(_thesis_rc()):
    fig, ax = plt.subplots(1, 3, figsize=(8, 2.5))
    ax[0].hist(dk_overall, bins=80)
    ax[0].set_title("$d_k$ distribution", fontsize=10); ax[0].set_xlabel("$d_k$", fontsize=9)
    order = np.argsort(dk_overall)
    hm = np.nanmean(dk_grid, axis=2)[order]
    im = ax[1].imshow(hm, aspect="auto", cmap="magma")
    ax[1].set_xticks(range(len(FAMILIES)))
    ax[1].set_xticklabels([_short(f) for f in FAMILIES], rotation=90, fontsize=9)
    ax[1].set_title("$d_k$ per corruption type (sorted)", fontsize=10)
    ax[1].set_ylabel("concept rank", fontsize=9); plt.colorbar(im, ax=ax[1])
    for fi, fam in enumerate(FAMILIES):
        ax[2].plot(SEVERITIES, np.nanmean(dk_grid[:, fi, :], axis=0), marker="o", ms=3,
                   label=_full(fam), lw=1, color=COLORS[fam])
    ax[2].set_title("mean $d_k$ by severity", fontsize=10)
    ax[2].set_xlabel("severity", fontsize=9); ax[2].set_ylabel("mean $d_k$", fontsize=9)
    ax[2].set_xticks(list(SEVERITIES))
    for a in ax:
        a.tick_params(labelsize=9)
    plt.tight_layout()
    r = fig.canvas.get_renderer()                      # legend bottom 4 pt above the highest panel title
    y0 = max(a.title.get_window_extent(r).y1 for a in ax) / fig.bbox.height + 4 / 72 / fig.get_figheight()
    fig.legend(*ax[2].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.5, y0), ncol=5, fontsize=9, frameon=False,
               handlelength=1.2, columnspacing=1.0)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
print("saved", OUT.relative_to(REPO))

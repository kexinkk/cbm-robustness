r"""CUB analogue of the ImageNet two-panel figure (ch5_genericity_2panel_retrain.pdf):
top-1 clean (left) and corrupted sev-3 mean (right) against the pruning depth K/K_full for
DCBM / LF-CBM / PCBM (attribute CAVs) under the family-recipe head retrain, 3 seeds,
d_k solid, random dashed with min-max band over the three draws, deployed head dotted.
Same layout, colours and x label as experiments/imagenet_pruned_bank_deployed_retrain/paper_figures.py
::fig_genericity (x label r"Relative bank size $K / K_{\mathrm{full}}$", identical string to paper_figures.py).

Reads results/cub/<fam>/runs/{dk,rand}<K>_seed<s>.json, full_seed<s>.json and deployed.json.
Writes figures/cub_genericity_2panel_retrain.pdf by default; main(out=...) / --out writes elsewhere
(the figure notebook writes figures/cub_genericity_2panel_retrain.pdf).
Version 1, 2026-11-01.
Version 2, 2026-11-06: x label "kept fraction" -> "pruning depth" (thesis convention); out parameter.
Version 3, 2026-11-06: legend "deployed full bank" -> "deployed full set" (thesis term "concept set"); nothing else changes.
Version 4, 2026-11-08: optional --extra (add CFM / SALF-CBM / SL-CBM, colours = FAMCOL of the thesis notebook) and
--dkn (draw those models with the normalized ranking d~_k, arms dkn<K>); --ystep sets the tick step (default 0.05).
Version 6, 2026-11-23: --disjoint draws the robust curve from the disjoint-pool arms dkd<K> (dknd<K> for --dkn
models), the default d_k of the thesis.
Version 5, 2026-11-21: --dkn models are labelled by name only (no ", robust (d~_k)" suffix); the caption
footnote carries the ranking. Nothing else changes.
Version 7, 2026-11-24: y axis in percent. Nothing else changes.
Version 8, 2026-11-25: axis titles "Relative bank size $K / K_{\mathrm{full}}$" (was "pruning depth ...") and "Top-1 accuracy"
percent=False / --no-percent keeps the fraction axis of the workshop file
(cub_genericity_2panel_retrain_pcbmdkn_dkd.pdf, written before version 7). Nothing else changes.
Without the flags the figure and the printout are unchanged. The extended run also prints d_k - random and
d_k - deployed (corrupted sev-3, pp, seed mean, pruned K only) per model.
If the shared span would push a panel below 0, that panel runs from 0 (same span); more than three models -> two-column model legend.

    python experiments/pruned_concepts_retrain_xfamily/cub_genericity_figure.py [--out PATH]
    python experiments/pruned_concepts_retrain_xfamily/cub_genericity_figure.py --extra cfm salfcbm slcbm --ystep 0.1 \
        --out figures/cub_genericity_2panel_retrain_6models.pdf [--dkn cfm slcbm]
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

mpl.use("Agg")
HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "cub"
OUT = HERE / "figures" / "cub_genericity_2panel_retrain.pdf"
FAMS = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM"}
KFULL = {"dcbm": 1024, "lfcbm": 329, "pcbm": 112}
COLOR = {"dcbm": "#1b6ca8", "lfcbm": "#c1121f", "pcbm": "#2a9d8f"}
# optional models (--extra); colours = FAMCOL in the figure notebook, K_full = results/cub/<fam>/dk_meta.json
EXTRA_FAMS = {"cfm": "CFM", "salfcbm": "SALF-CBM", "slcbm": "SL-CBM"}
KFULL.update({"cfm": 8192, "salfcbm": 370, "slcbm": 112})
COLOR.update({"cfm": "#e6a03c", "salfcbm": "#7b2cbf", "slcbm": "#6c757d"})
SEEDS = (0, 1, 2)


def paper_rc():
    return {"text.usetex": True, "font.family": "serif",
            "text.latex.preamble": r"\usepackage{lmodern}\usepackage{amsmath}\usepackage{amssymb}",
            "axes.grid": False, "font.size": 11, "axes.labelsize": 11,
            "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8, "figure.dpi": 120}


def runs_long(fam: str, dk_prefix: str = "dk") -> pd.DataFrame:
    """One row per (kind, K, seed): clean, corrupt (sev-3 mean). The full bank is reused for both arms.
    dk_prefix="dkn" takes the normalized-ranking arms dkn<K> as the robust curve."""
    if dk_prefix != "dk":
        import re
        rows = []
        for p in (RES / fam / "runs").glob("*.json"):
            r = json.loads(p.read_text())
            arm = r["arm"]
            if arm == "full":
                for kind in ("dk", "rand"):
                    rows.append((kind, KFULL[fam], r["seed"], r["clean"], r["corrupt_sev3"]))
            elif re.fullmatch(rf"({dk_prefix}|rand)\d+", arm):
                kind = "rand" if arm.startswith("rand") else "dk"
                rows.append((kind, int(r["K"]), r["seed"], r["clean"], r["corrupt_sev3"]))
        d = pd.DataFrame(rows, columns=["kind", "K", "seed", "clean", "corrupt"])
        assert (d.groupby(["kind", "K"]).seed.nunique() == len(SEEDS)).all(), d.groupby(["kind", "K"]).seed.nunique()
        return d
    rows = []
    for p in (RES / fam / "runs").glob("*.json"):
        r = json.loads(p.read_text())
        arm = r["arm"]
        if arm == "full":
            for kind in ("dk", "rand"):
                rows.append((kind, KFULL[fam], r["seed"], r["clean"], r["corrupt_sev3"]))
        elif arm.startswith(("dk", "rand")) and not arm.startswith(("dkd", "dkn")):
            kind = "dk" if arm.startswith("dk") else "rand"
            rows.append((kind, int(r["K"]), r["seed"], r["clean"], r["corrupt_sev3"]))
    d = pd.DataFrame(rows, columns=["kind", "K", "seed", "clean", "corrupt"])
    assert (d.groupby(["kind", "K"]).seed.nunique() == len(SEEDS)).all(), d.groupby(["kind", "K"]).seed.nunique()
    return d


def deployed(fam: str) -> tuple[float, float]:
    r = json.loads((RES / fam / "deployed.json").read_text())
    return float(r["clean"]), float(r["corrupt_by_sev"]["3"])


def series(d: pd.DataFrame, kind: str) -> pd.DataFrame:
    g = d[d.kind == kind].groupby("K")
    return pd.DataFrame({"clean": g.clean.mean(), "corrupt": g.corrupt.mean(),
                         "lo": g.corrupt.min(), "hi": g.corrupt.max()}).sort_index()


def ylim(ax, vals, step):
    lo, hi = np.floor(min(vals) / step) * step, np.ceil(max(vals) / step) * step
    ax.set_ylim(lo, hi); ax.set_yticks(np.round(np.arange(lo, hi + step / 2, step), 3))


def same_span(axes_vals, step):
    """Same y-span on both panels (same height per accuracy point); on CUB the clean range is
    the wider one, so the span is the larger of the two, anchored one step above each panel's data."""
    span = max(np.ceil(max(v) / step) * step + step - np.floor(min(v) / step) * step for _, v in axes_vals)
    for ax, v in axes_vals:
        hi = np.ceil(max(v) / step) * step + step
        lo = hi - span
        if lo < 0:                     # six-model figure only: never a negative accuracy axis, keep the span
            lo, hi = 0.0, span
        assert lo <= min(v), (lo, min(v))
        ax.set_ylim(lo, hi); ax.set_yticks(np.round(np.arange(lo, hi + step / 2, step), 3))


def main(out: Path = OUT, extra=(), dkn=(), ystep=0.05, ylim_clean=None, ylim_corr=None, only=(), disjoint=False, percent=True):
    """Version 5, 2026-11-08: ylim_clean / ylim_corr = (lo, hi) fix the panel ranges (ticks at ystep); default None keeps same_span.
    only = subset of model keys to draw; default all."""
    fams = {**FAMS, **{f: EXTRA_FAMS[f] for f in extra}}
    if only:
        assert set(only) <= set(fams), (only, list(fams)); fams = {f: fams[f] for f in only}
    assert set(dkn) <= set(fams), dkn
    with mpl.rc_context(paper_rc()):
        fig, (axc, axk) = plt.subplots(1, 2, figsize=(7.0, 3.0))
        vc, vk = [], []
        for fam, name in fams.items():
            d = runs_long(fam, ("dknd" if fam in dkn else "dkd") if disjoint else ("dkn" if fam in dkn else "dk"))
            dk, rd = series(d, "dk"), series(d, "rand")
            x, xr = dk.index / KFULL[fam], rd.index / KFULL[fam]
            col = COLOR[fam]
            dep_c, dep_k = deployed(fam)
            axc.plot(x, dk.clean, "-", color=col, lw=1.6)
            axc.plot(xr, rd.clean, "--", color=col, lw=1.0, alpha=0.7)
            axk.plot(x, dk.corrupt, "-", color=col, lw=1.6)
            axk.plot(xr, rd.corrupt, "--", color=col, lw=1.0, alpha=0.7)
            axk.fill_between(xr, rd.lo, rd.hi, color=col, alpha=0.10, lw=0)
            axc.axhline(dep_c, ls=":", color=col, lw=1.1)
            axk.axhline(dep_k, ls=":", color=col, lw=1.1)
            vc += [*dk.clean, *rd.clean, dep_c]
            vk += [*dk.corrupt, *rd.lo, dep_k]
            print(f"{name}: K={list(dk.index)} dk corr={np.round(100*dk.corrupt.values,2)} rand corr={np.round(100*rd.corrupt.values,2)} deployed={100*dep_k:.2f}/{100*dep_c:.2f}")
            if extra or dkn:
                pr = dk.index[dk.index < KFULL[fam]]
                g_r = 100 * (dk.corrupt[pr] - rd.corrupt[pr]); g_d = 100 * (dk.corrupt[pr] - dep_k)
                rk = "dkn" if fam in dkn else "dk"
                print(f"  {name} [{rk}] K={list(pr)}: {rk}-random {g_r.min():+.2f}..{g_r.max():+.2f} pp"
                      f" ({np.round(g_r.values, 2)}); {rk}-deployed {g_d.min():+.2f}..{g_d.max():+.2f} pp ({np.round(g_d.values, 2)})")
        if ylim_clean is not None and ylim_corr is not None:      # author-chosen ranges (2026-11-08), ticks at ystep
            for ax, (lo, hi) in ((axc, ylim_clean), (axk, ylim_corr)):
                ax.set_ylim(lo, hi); ax.set_yticks(np.round(np.arange(lo, hi + ystep / 2, ystep), 3))
        else:
            same_span([(axk, vk), (axc, vc)], ystep)
        for ax, ttl in ((axc, "Clean"), (axk, "Corrupted (sev-3 mean)")):
            ax.set_title(ttl); ax.set_xlabel(r"Relative bank size $K / K_{\mathrm{full}}$")   # v8 axis titles
            ax.set_ylabel(r"Top-1 accuracy (\%)" if percent else "Top-1 accuracy"); ax.set_xlim(0.0, 1.03)
            if percent: ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"${100 * v:g}$"))   # v7 percent axis
            ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0]); ax.grid(True, alpha=0.25, lw=0.5)
        fam_h = [Line2D([0], [0], color=COLOR[f], lw=1.6,
                        label=n) for f, n in fams.items()]  # v5: name only; the caption footnote carries the ranking
        arm_h = [Line2D([0], [0], color="0.3", lw=1.6, ls="-", label=r"robust ($d_k$)"),
                 Line2D([0], [0], color="0.3", lw=1.0, ls="--", label="random"),
                 Line2D([0], [0], color="0.3", lw=1.1, ls=":", label="deployed full set")]
        two_col = {"ncol": 2, "columnspacing": 0.6, "handletextpad": 0.4} if len(fam_h) > 3 else {}
        axc.add_artist(axc.legend(handles=fam_h, loc="lower right", frameon=False,
                                  handlelength=1.2 if two_col else 1.6, **two_col))
        axk.legend(handles=arm_h, loc="lower right", frameon=False, handlelength=2.0)
        plt.tight_layout(); fig.savefig(out, bbox_inches="tight", pad_inches=0.02); plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--extra", nargs="*", default=[], choices=list(EXTRA_FAMS),
                    help="add these models (default none = the three-model figure)")
    ap.add_argument("--dkn", nargs="*", default=[], help="models drawn with the normalized ranking d~_k (arms dkn<K>)")
    ap.add_argument("--ystep", type=float, default=0.05, help="y tick step (default 0.05 = the three-model figure)")
    ap.add_argument("--ylim-clean", nargs=2, type=float, default=None, metavar=("LO", "HI"), help="fixed y range of the clean panel (with --ylim-corr)")
    ap.add_argument("--ylim-corr", nargs=2, type=float, default=None, metavar=("LO", "HI"), help="fixed y range of the corrupted panel (with --ylim-clean)")
    ap.add_argument("--only", nargs="*", default=[], help="draw only these model keys (dcbm lfcbm pcbm cfm salfcbm slcbm), in this order")
    ap.add_argument("--disjoint", action="store_true", help="v6: robust curve = disjoint-pool arms dkd<K> / dknd<K>")
    ap.add_argument("--no-percent", action="store_true", help="v8: fraction y axis (the workshop file); default percent")
    a = ap.parse_args()
    main(a.out, tuple(a.extra), tuple(a.dkn), a.ystep, a.ylim_clean, a.ylim_corr, tuple(a.only), a.disjoint, not a.no_percent)

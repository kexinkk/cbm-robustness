#!/usr/bin/env python
r"""Retrain versions of the five d_k-selection paper figures.

Same layouts as the refit producers in notebooks/2_concept_shift_robust_set_genericity.ipynb
(cells 28-30) and notebooks/2_concept_shift_robust_set.ipynb (cell 31), but reading the
family-recipe head retrain:
  DCBM          experiments/imagenet_pruned_bank_deployed_retrain/eval_results.jsonl
  LF-CBM, PCBM  experiments/imagenet_pruned_concepts_family_retrain/results.csv
Writes figures/<name>_retrain.pdf. Every panel
carries the deployed full-bank head as a dotted horizontal reference (no best-K marker,
author 2026-10-28: the claim is the plateau above the dotted line, not one K).

    python experiments/imagenet_pruned_bank_deployed_retrain/paper_figures.py

Version 2, 2026-10-28 (v2: deployed full-bank lines; K* marker removed).
Version 3, 2026-11-06: fig_genericity takes out / full_label; `--genericity PATH` draws only that figure with the
legend "deployed full set" (paper term "concept set") to PATH. The default run and figures/ are unchanged.

    python experiments/imagenet_pruned_bank_deployed_retrain/paper_figures.py --genericity figures/ch5_genericity_2panel_retrain.pdf
Version 4, 2026-11-08: with --genericity only, optional --extra cfm salfcbm adds CFM / SALF-CBM from
experiments/pruned_concepts_retrain_xfamily/results/imagenet/<fam>/ (per-run files, deployed.json; colours = FAMCOL of the
paper notebook), --dkn cfm draws CFM with the normalized ranking d~_k (arms dkn<K>), --ystep sets the tick step.
Without these flags every output is unchanged. The extended run prints d_k - random and d_k - deployed per model.
More than three models -> two-column model legend.
Version 6, 2026-11-23: --disjoint draws the robust curve from the dkd<K> arms (d_k on the disjoint training pool,
the default d_k of the thesis); DCBM dkd cells come from eval_results.jsonl plus eval_results_vast.jsonl.
Version 7, 2026-11-24: the --genericity variant (out given) has the y axis in percent.
Version 8, 2026-11-25: axis titles "Relative bank size $K / K_{\mathrm{full}}$" and "Top-1 accuracy"; percent is an
explicit parameter of fig_genericity.

    python experiments/imagenet_pruned_bank_deployed_retrain/paper_figures.py --disjoint --extra cfm salfcbm --dkn cfm \
        --genericity figures/ch5_genericity_2panel_retrain_cfm_dkn_dkd.pdf

    python experiments/imagenet_pruned_bank_deployed_retrain/paper_figures.py --extra cfm salfcbm --ystep 0.05 \
        --genericity figures/ch5_genericity_2panel_retrain_5models.pdf [--dkn cfm]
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
REPO = HERE.parents[1]
OUT = REPO / "figures"
FAM_CSV = REPO / "experiments/imagenet_pruned_concepts_family_retrain/results.csv"
KFULL = {"DCBM": 2048, "LF-CBM": 4589, "PCBM-mmL": 4589}
COLOR = {"DCBM": "#1b6ca8", "LF-CBM": "#c1121f", "PCBM-mmL": "#2a9d8f"}
LABEL = {"DCBM": "DCBM", "LF-CBM": "LF-CBM", "PCBM-mmL": "PCBM"}
KMIN = 200  # DCBM K<200 dropped, as in the refit figures
# deployed full-bank heads, full 50k test (tab:genericity "Deployed reference"; retrain_dk.md S4)
DEPLOYED = {"DCBM": (0.6977, 0.4513), "LF-CBM": (0.7548, 0.5320), "PCBM-mmL": (0.7204, 0.4968)}
# optional models (--extra): per-run retrain files of the six-model pruning study; K_full = dk_meta.json,
# colours = FAMCOL in the figure notebook, deployed values read from deployed.json at run time
XFAM_RES = REPO / "experiments/pruned_concepts_retrain_xfamily/results/imagenet"
XFAM = {"cfm": "CFM", "salfcbm": "SALF-CBM"}
KFULL.update({"CFM": 8192, "SALF-CBM": 4751})
COLOR.update({"CFM": "#e6a03c", "SALF-CBM": "#7b2cbf"})
LABEL.update({"CFM": "CFM", "SALF-CBM": "SALF-CBM"})


def paper_rc():
    """= _paper_rc() of the notebooks (usetex + lmodern)."""
    return {"text.usetex": True, "font.family": "serif",
            "text.latex.preamble": r"\usepackage{lmodern}\usepackage{amsmath}\usepackage{amssymb}",
            "axes.grid": False, "font.size": 11, "axes.labelsize": 11,
            "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8, "figure.dpi": 120}


def save(fig, name):
    p = OUT / name
    assert p.stem.endswith(("_retrain", "_retrain_dkd")), p   # never overwrite the refit figures
    fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    print("saved", p.relative_to(REPO))


# ----------------------------------------------------------------------------- data
def dcbm_long(robust: str = "dk") -> pd.DataFrame:
    """One row per (arm kind, K, seed): clean, corrupt (sev-3 mean). 'full' is K=2048.
    robust="dkd" (v6): the disjoint-pool arms become kind 'dk' (eval_results.jsonl + eval_results_vast.jsonl)."""
    files = [HERE / "eval_results.jsonl"] + ([HERE / "eval_results_vast.jsonl"] if robust == "dkd" else [])
    rows = [json.loads(l) for f in files if f.exists() for l in f.read_text().splitlines()]
    d = pd.DataFrame(rows).drop_duplicates(["arm", "seed"], keep="first")   # cluster row wins over the Vast rerun
    d = d[~d.arm.str.startswith("loco_")]
    d["kind"] = d.arm.str.replace(r"\d+$", "", regex=True)
    if robust == "dkd":                                   # dkd -> dk, dkdres -> dkres (train-split case study)
        d = d[~d.kind.isin(["dk", "dkres"])]
        d.loc[d.kind == "dkd", "kind"] = "dk"; d.loc[d.kind == "dkdres", "kind"] = "dkres"
    d = d.rename(columns={"corrupt_mean": "corrupt"})[["kind", "K", "seed", "clean", "corrupt"]]
    full = d[d.kind == "full"]
    # at the full bank every arm keeps all concepts: reuse the full-bank heads
    ext = [full.assign(kind=k) for k in ("dk", "rand", "native", "geom", "dkres")]
    return pd.concat([d[d.kind != "full"], *ext], ignore_index=True)


def family_long(fam: str, robust: str = "dk") -> pd.DataFrame:
    d = pd.read_csv(FAM_CSV)
    d = d[(d.family == fam) & ~d.arm.str.startswith("loco_")].copy()
    d["kind"] = d.arm.str.replace(r"\d+$", "", regex=True)
    if robust == "dkd":                                   # v6: disjoint-pool arms as the robust curve
        d = d[d.kind != "dk"]; d.loc[d.kind == "dkd", "kind"] = "dk"
    else:
        d = d[d.kind != "dkd"]
    d = d.rename(columns={"corrupt_sev3": "corrupt"})[["kind", "K", "seed", "clean", "corrupt"]]
    full = d[d.kind == "full"]
    ext = [full.assign(kind=k) for k in ("dk", "rand")]
    return pd.concat([d[d.kind != "full"], *ext], ignore_index=True)


def xfamily_long(fam: str, dk_prefix: str = "dk") -> pd.DataFrame:
    """Per-run files of results/imagenet/<fam>/runs: rows (kind, K, seed, clean, corrupt sev-3 mean).
    dk_prefix="dkn" takes the normalized-ranking arms as the robust curve; the full set is reused for both arms."""
    import re
    rows = []
    for p in (XFAM_RES / fam / "runs").glob("*.json"):
        r = json.loads(p.read_text())
        if r["arm"] == "full":
            rows += [(k, KFULL[XFAM[fam]], r["seed"], r["clean"], r["corrupt_sev3"]) for k in ("dk", "rand")]
        elif re.fullmatch(rf"({dk_prefix}|rand)\d+", r["arm"]):
            rows.append(("rand" if r["arm"].startswith("rand") else "dk", int(r["K"]), r["seed"], r["clean"], r["corrupt_sev3"]))
    d = pd.DataFrame(rows, columns=["kind", "K", "seed", "clean", "corrupt"])
    n = d.groupby(["kind", "K"]).seed.nunique()
    if (n != 3).any():
        print(f"note {fam}: seeds per (arm, K) != 3: {n[n != 3].to_dict()}")
    r = json.loads((XFAM_RES / fam / "deployed.json").read_text())
    DEPLOYED[XFAM[fam]] = (float(r["clean"]), float(r["corrupt_by_sev"]["3"]))
    return d


def series(d: pd.DataFrame, kind: str) -> pd.DataFrame:
    g = d[(d.kind == kind) & (d.K >= KMIN)].groupby("K")
    return pd.DataFrame({"clean": g.clean.mean(), "corrupt": g.corrupt.mean(),
                         "clean_s": g.clean.std().fillna(0), "corrupt_s": g.corrupt.std().fillna(0),
                         "lo": g.corrupt.min(), "hi": g.corrupt.max()}).sort_index()


def best_k(dk: pd.DataFrame, k_full: int) -> int:
    """Best-accuracy K: highest corrupted accuracy of the d_k arm among pruned banks."""
    return int(dk.corrupt[dk.index < k_full].idxmax())


def deployed_line(ax, fam, metric, color="0.35", label=None):
    y = DEPLOYED[fam][0 if metric == "clean" else 1]
    ax.axhline(y, ls=":", color=color, lw=1.1, label=label)
    return y


def ylim(ax, vals, step):
    lo, hi = np.floor(min(vals) / step) * step, np.ceil(max(vals) / step) * step
    ax.set_ylim(lo, hi); ax.set_yticks(np.round(np.arange(lo, hi + step / 2, step), 3))


def match_span(ax_ref, ax, vals, step):
    """Give `ax` the y-span of `ax_ref` (same height per accuracy point on both panels),
    top one step above the data, so the lower-right legend has room."""
    span = np.diff(ax_ref.get_ylim())[0]
    hi = np.ceil(max(vals) / step) * step + step
    lo = hi - span
    assert lo <= min(vals), (lo, min(vals))
    ax.set_ylim(lo, hi); ax.set_yticks(np.round(np.arange(lo, hi + step / 2, step), 3))


# ---------------------------------------------------------------------------- figures
def fig_genericity(data, out=None, full_label="deployed full bank", step=0.02, dkn=(), ylim_clean=None, ylim_corr=None, percent=None):
    """Version 5, 2026-11-08: ylim_clean / ylim_corr = (lo, hi) fix the panel ranges (ticks at step); default None keeps ylim + match_span.
    Version 8: percent = y axis in percent; None = percent when out is given, fraction otherwise."""
    if percent is None: percent = out is not None
    with mpl.rc_context(paper_rc()):
        fig, (axc, axk) = plt.subplots(1, 2, figsize=(7.0, 3.0))
        vc, vk = [], []
        for fam, d in data.items():
            dk, rd = series(d, "dk"), series(d, "rand")
            x, xr = dk.index / KFULL[fam], rd.index / KFULL[fam]
            col = COLOR[fam]
            axc.plot(x, dk.clean, "-", color=col, lw=1.6)
            axc.plot(xr, rd.clean, "--", color=col, lw=1.0, alpha=0.7)
            axk.plot(x, dk.corrupt, "-", color=col, lw=1.6)
            axk.plot(xr, rd.corrupt, "--", color=col, lw=1.0, alpha=0.7)
            axk.fill_between(xr, rd.lo, rd.hi, color=col, alpha=0.10, lw=0)
            vc += [*dk.clean, *rd.clean, deployed_line(axc, fam, "clean", col)]
            vk += [*dk.corrupt, *rd.lo, deployed_line(axk, fam, "corrupt", col)]
            if out is not None and len(data) > 3:           # extended paper variant: numbers behind the caption
                pr = dk.index[dk.index < KFULL[fam]]
                g_r = 100 * (dk.corrupt[pr] - rd.corrupt[pr]); g_d = 100 * (dk.corrupt[pr] - DEPLOYED[fam][1])
                rk = "dkn" if fam in dkn else "dk"
                print(f"  {LABEL[fam]} [{rk}] K={list(pr)}: {rk}-random {g_r.min():+.2f}..{g_r.max():+.2f} pp"
                      f" ({np.round(g_r.values, 2)}); {rk}-deployed {g_d.min():+.2f}..{g_d.max():+.2f} pp ({np.round(g_d.values, 2)})")
        if ylim_clean is not None and ylim_corr is not None:      # author-chosen ranges (2026-11-08), ticks at step
            for ax, (lo, hi) in ((axc, ylim_clean), (axk, ylim_corr)):
                ax.set_ylim(lo, hi); ax.set_yticks(np.round(np.arange(lo, hi + step / 2, step), 3))
        else:
            ylim(axk, vk, step); match_span(axk, axc, vc, step)
        for ax, ttl in ((axc, "Clean"), (axk, "Corrupted (sev-3 mean)")):
            ax.set_title(ttl); ax.set_xlabel(r"Relative bank size $K / K_{\mathrm{full}}$")   # v8 axis titles
            ax.set_ylabel(r"Top-1 accuracy (\%)" if percent else "Top-1 accuracy"); ax.set_xlim(0.0, 1.03)
            if percent: ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"${100 * v:g}$"))   # v7 percent axis
            ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0]); ax.grid(True, alpha=0.25, lw=0.5)
        fam_h = [Line2D([0], [0], color=COLOR[f], lw=1.6,
                        label=(LABEL[f] + r", robust ($\tilde d_k$)") if f in dkn else LABEL[f]) for f in data]
        arm_h = [Line2D([0], [0], color="0.3", lw=1.6, ls="-", label=r"robust ($d_k$)"),
                 Line2D([0], [0], color="0.3", lw=1.0, ls="--", label="random"),
                 Line2D([0], [0], color="0.3", lw=1.1, ls=":", label=full_label)]
        two_col = {"ncol": 2, "columnspacing": 0.6, "handletextpad": 0.4} if len(fam_h) > 3 else {}
        axc.add_artist(axc.legend(handles=fam_h, loc="lower right", frameon=False,
                                  handlelength=1.2 if two_col else 1.6, **two_col))
        axk.legend(handles=arm_h, loc="lower right", frameon=False, handlelength=2.0)
        plt.tight_layout()
        if out is None:
            save(fig, "ch5_genericity_2panel_retrain.pdf")
        else:                                            # paper variant, written to a caller-chosen path
            fig.savefig(out, bbox_inches="tight", pad_inches=0.02); print("saved", out)
        plt.close(fig)


def fig_capacity(d, out="ch5_pruning_capacity_matched_retrain.pdf"):
    pr, rd, na = series(d, "dk"), series(d, "rand"), series(d, "native")
    K = list(pr.index)
    with mpl.rc_context(paper_rc()):
        fig, (axc, axk) = plt.subplots(1, 2, figsize=(7.0, 3.0))
        B, G, R = "#1b6ca8", "#8d99ae", "#c1121f"
        axc.plot(K, pr.clean, "-o", color=B, lw=1.6, ms=3.5, label=r"prune (lowest $d_k$)")
        axc.plot(K, rd.clean, "--s", color=G, lw=1.1, ms=3, label="random subset")
        axc.plot(K, na.clean, ":^", color=R, lw=1.1, ms=3, label=r"native $K$-means")
        axk.plot(K, pr.corrupt, "-o", color=B, lw=1.6, ms=3.5)
        axk.plot(K, rd.corrupt, "--s", color=G, lw=1.1, ms=3)
        axk.fill_between(K, rd.lo, rd.hi, color=G, alpha=0.18, lw=0)
        axk.plot(K, na.corrupt, ":^", color=R, lw=1.1, ms=3)
        fc = deployed_line(axc, "DCBM", "clean", label="deployed full bank")
        fk = deployed_line(axk, "DCBM", "corrupt")
        ylim(axk, [*pr.corrupt, *rd.lo, *na.corrupt, fk], 0.02)
        match_span(axk, axc, [*pr.clean, *rd.clean, *na.clean, fc], 0.02)
        for ax, ttl in ((axc, "Clean"), (axk, "Corrupted (sev-3 mean)")):
            ax.set_title(ttl); ax.set_xlabel(r"bank size $K$")
            ax.axvline(2048, color="0.6", lw=0.8, alpha=0.6); ax.grid(True, alpha=0.25, lw=0.5)
        axc.set_ylabel("top-1 accuracy"); axc.legend(loc="lower right", frameon=False)
        plt.tight_layout(); save(fig, out); plt.close(fig)


def fig_family(d, out, col, fam):
    dk, rd = series(d, "dk"), series(d, "rand")
    K = list(dk.index)
    with mpl.rc_context(paper_rc()):
        fig, (axc, axk) = plt.subplots(1, 2, figsize=(7.0, 3.0))
        axc.plot(K, dk.clean, "-o", color=col, lw=1.6, ms=3.5, label=r"robust ($d_k$)")
        axc.plot(K, rd.clean, "--s", color="0.5", lw=1.1, ms=3, label="random")
        axk.plot(K, dk.corrupt, "-o", color=col, lw=1.6, ms=3.5)
        axk.plot(K, rd.corrupt, "--s", color="0.5", lw=1.1, ms=3)
        axk.fill_between(K, rd.lo, rd.hi, color="0.5", alpha=0.15, lw=0)
        fc = deployed_line(axc, fam, "clean", label="deployed full bank")
        fk = deployed_line(axk, fam, "corrupt")
        for ax, ttl in ((axc, "Clean"), (axk, "Corrupted (sev-3 mean)")):
            ax.set_title(ttl); ax.set_xlabel(r"bank size $K$"); ax.grid(True, alpha=0.25, lw=0.5)
        # equal span on both panels so a margin has the same height clean and corrupted
        vc, vk = [*dk.clean, *rd.clean, fc], [*dk.corrupt, *rd.lo, fk]
        span = max(max(vc) - min(vc), max(vk) - min(vk))
        span = np.ceil(span / 0.01) * 0.01 + 0.01
        for ax, v in ((axc, vc), (axk, vk)):
            lo = np.floor((min(v) + max(v) - span) / 2 / 0.005) * 0.005
            ax.set_ylim(lo, lo + span)
        axc.set_ylabel("top-1 accuracy"); axc.legend(loc="lower right", frameon=False)
        plt.tight_layout(); save(fig, out); plt.close(fig)


GEOM_OUT = "ch5_pruning_vs_geom_retrain.pdf"      # v6: --disjoint writes the _dkd variant


def fig_geom(d):
    KGRID = [200, 400, 800, 1200, 1600, 2048]
    xpos = {k: i for i, k in enumerate(KGRID)}
    style = {"dk": ("^-", 2, r"prune ($d_k$)"), "geom": ("o-", 0, "prune (min-side)"),
             "dkres": ("s-", 1, r"prune ($d_k \perp$ min-side)"), "rand": ("v-", 4, "prune (random)")}
    with mpl.rc_context(paper_rc()):
        cyc = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        fig, ax = plt.subplots(1, 2, figsize=(7, 3))
        for j, (metric, ttl) in enumerate([("clean", "clean (test)"), ("corrupt", "corrupt (sev-3 mean)")]):
            fb = DEPLOYED["DCBM"][0 if metric == "clean" else 1]
            ax[j].axhline(fb, ls=":", c="0.45", label="deployed full bank" if j == 0 else "_nolegend_")
            for kind, (fmt, ci, lab) in style.items():
                g = series(d, kind).reindex(KGRID).dropna()
                ax[j].errorbar([xpos[k] for k in g.index], g[metric], yerr=g[f"{metric}_s"],
                               fmt=fmt, color=cyc[ci], capsize=3, label=lab)
            ax[j].set_xticks(range(len(KGRID))); ax[j].set_xticklabels(KGRID)
            ax[j].set_xlabel("$K$ wanted (capacity)"); ax[j].set_ylabel("accuracy"); ax[j].set_title(ttl)
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5, fontsize=9, frameon=False)
        plt.tight_layout(); save(fig, GEOM_OUT); plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--genericity", type=Path, default=None, metavar="PATH",
                    help="draw only the two-panel figure with the legend 'deployed full set' to PATH; figures/ is not touched")
    ap.add_argument("--extra", nargs="*", default=[], choices=list(XFAM),
                    help="with --genericity: add these models (default none = the three-model figure)")
    ap.add_argument("--dkn", nargs="*", default=[], choices=list(XFAM),
                    help="with --genericity: extra models drawn with the normalized ranking d~_k")
    ap.add_argument("--ystep", type=float, default=0.02, help="with --genericity: y tick step (default 0.02)")
    ap.add_argument("--ylim-clean", nargs=2, type=float, default=None, metavar=("LO", "HI"), help="with --genericity: fixed y range of the clean panel (with --ylim-corr)")
    ap.add_argument("--ylim-corr", nargs=2, type=float, default=None, metavar=("LO", "HI"), help="with --genericity: fixed y range of the corrupted panel (with --ylim-clean)")
    ap.add_argument("--only", nargs="*", default=[], help="with --genericity: draw only these model keys (dcbm lfcbm pcbm cfm salfcbm), in this order")
    ap.add_argument("--disjoint", action="store_true", help="robust curve = dkd<K> arms (d_k on the disjoint training pool); writes *_retrain_dkd.pdf")
    args = ap.parse_args()
    assert args.genericity is not None or not (args.extra or args.dkn), "--extra/--dkn need --genericity"
    assert set(args.dkn) <= set(args.extra), "--dkn models must be in --extra"
    robust = "dkd" if args.disjoint else "dk"
    dc = dcbm_long(robust)
    fams = {"DCBM": dc, "LF-CBM": family_long("lfcbm", robust), "PCBM-mmL": family_long("pcbm_mmL", robust)}
    if args.disjoint and args.genericity is None:
        fig_genericity(fams, out=OUT / "ch5_genericity_2panel_retrain_dkd.pdf", full_label="deployed full set")
        GEOM_OUT = "ch5_pruning_vs_geom_retrain_dkd.pdf"
        if (dc.kind == "dkres").any():
            fig_geom(dc); fig_capacity(dc, "ch5_pruning_capacity_matched_retrain_dkd.pdf")
            g = series(dc, "dk"); print("dkd arm K->corrupt:", {int(k): round(100 * v, 2) for k, v in g.corrupt.items()})
        fig_family(fams["LF-CBM"], "ch5_lfcbm_selection_retrain_dkd.pdf", COLOR["LF-CBM"], "LF-CBM")
        fig_family(fams["PCBM-mmL"], "ch5_pcbm_mmL_selection_retrain_dkd.pdf", COLOR["PCBM-mmL"], "PCBM-mmL")
        raise SystemExit(0)
    if args.genericity is not None:
        for f in args.extra:      # --disjoint takes the training-pool arms dkd / dknd of the extra models
            fams[XFAM[f]] = xfamily_long(f, ("dknd" if f in args.dkn else "dkd") if args.disjoint else ("dkn" if f in args.dkn else "dk"))
        if args.only:                      # option B (2026-11-08): subset of models, in the given order
            key = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM-mmL", **XFAM}
            fams = {key[f]: fams[key[f]] for f in args.only}
        fig_genericity(fams, out=args.genericity, full_label="deployed full set", step=args.ystep,
                       dkn={XFAM[f] for f in args.dkn}, ylim_clean=args.ylim_clean, ylim_corr=args.ylim_corr)
        raise SystemExit(0)
    fig_genericity(fams)
    fig_capacity(dc)
    fig_family(fams["LF-CBM"], "ch5_lfcbm_selection_retrain.pdf", COLOR["LF-CBM"], "LF-CBM")
    fig_family(fams["PCBM-mmL"], "ch5_pcbm_mmL_selection_retrain.pdf", COLOR["PCBM-mmL"], "PCBM-mmL")
    fig_geom(dc)
    for fam, d in fams.items():                      # numbers behind the captions
        dk, rd = series(d, "dk"), series(d, "rand")
        kb = best_k(dk, KFULL[fam])
        over = dk.index[(dk.corrupt > DEPLOYED[fam][1]) & (dk.index < KFULL[fam])].tolist()
        print(fam, f"best K {kb}: dk {dk.corrupt[kb]*100:.2f} - deployed {DEPLOYED[fam][1]*100:.2f}"
              f" = {(dk.corrupt[kb]-DEPLOYED[fam][1])*100:+.2f}; clean {(dk.clean[kb]-DEPLOYED[fam][0])*100:+.2f};"
              f" rand {rd.corrupt[kb]*100:.2f}; K above deployed: {over}")

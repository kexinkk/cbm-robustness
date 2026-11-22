#!/usr/bin/env python
"""E11 figure (added 2026-10-30): direction A vs B on the paper's cardinal image (paper_figures.EXAMPLES["cub"]).

One row per model: clean input, clean top-3 concepts (direction A, by contribution to the true class) with maps,
corrupted input, corrupted top-3 (direction B, by contribution to the predicted class) with maps. A concept present
in both top-5 sets is framed green (retained); clean concepts absent from the corrupted top-5 are titled in grey.
Writes fig/direction_b_cardinal.pdf (+ .png preview). CPU, main env.

    python fig_direction_b.py [--cond gaussian_noise_s3]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

import exp_common as C  # noqa: E402
import figures as FG  # noqa: E402
import paper_figures as PF  # noqa: E402

FAMS = ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"]
GREEN = "#1a9850"


def frame(ax, colour, lw=2.6):
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(colour); sp.set_linewidth(lw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="gaussian_noise_s3")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    ds, i, k, cond = "cub", PF.EXAMPLES["cub"], a.k, a.cond
    corr, sev = cond.rsplit("_s", 1)
    out = C.HERE / "fig"; out.mkdir(exist_ok=True)
    with matplotlib.rc_context(PF.thesis_rc()):
        fig, axes = plt.subplots(len(FAMS), 2 * (k + 1), figsize=(2.0 * 2 * (k + 1), 2.15 * len(FAMS)),
                                 gridspec_kw={"wspace": 0.05, "hspace": 0.42})
        for r, fam in enumerate(FAMS):
            A = FG.load(ds, fam, "clean")
            B = torch.load(C.HERE / ds / fam / "maps_corrupted" / f"{cond}.pt", map_location="cpu")
            ca, cb = [int(x) for x in A["concepts"][i]], [int(x) for x in B["concepts"][i]]
            names = FG.concept_names(ds, fam)
            for half, (src, cs, other, d, mark) in enumerate(((("clean", ca, cb, A, A["pred"][i] == A["y"][i])),
                                                              ((cond, cb, ca, B, B["pred"][i] == B["y"][i])))):
                c0 = half * (k + 1)
                PF._cell(axes[r, c0], ds, src, i)
                tag = "clean" if half == 0 else f"{PF.CORR_LABEL[corr]} s{sev}"
                axes[r, c0].set_title(f"{tag}\npred " + (r"$\checkmark$" if bool(mark) else r"$\times$"), fontsize=8)
                for j in range(k):
                    ax = axes[r, c0 + 1 + j]
                    PF._cell(ax, ds, src, i, d["maps"][i, j])
                    kept = cs[j] in other
                    if kept:
                        frame(ax, GREEN)
                    ax.set_title(PF.texsafe(PF._wrap(names[cs[j]], 20)), fontsize=7, linespacing=0.9,
                                 color="black" if kept or half == 1 else "0.5")
            axes[r, 0].set_ylabel(f"{PF.FAM_LABEL[fam]}\n({PF.MAP_LABEL[fam]})", fontsize=10)
        fig.suptitle(f"CUB · {PF.texsafe(PF.class_name(ds, i))}: clean top-{k} (true class, left) vs corrupted top-{k} "
                     f"(predicted class, right); green frame = in both top-5", fontsize=11, y=0.995)
        fig.savefig(out / "direction_b_cardinal.pdf", bbox_inches="tight", pad_inches=0.02)
        fig.savefig(out / "direction_b_cardinal.png", bbox_inches="tight", pad_inches=0.02, dpi=90)
    print(out / "direction_b_cardinal.pdf")


if __name__ == "__main__":
    main()

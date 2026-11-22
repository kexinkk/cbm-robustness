"""RQ3 figures (added 2026-10-21).

Conventions: LaTeX serif (lmodern) rc,
CORR_LABEL names, PDF with bbox_inches="tight", pad 0.02. Every figure is one model on one image:
  overview   rows = clean / Gaussian noise / salt & pepper at one severity; columns = input (no map),
             top-5 concepts by contribution, class map
  severity   rows = class map and top-1 concept per corruption; columns = input (no map), clean, sev 1-5
Example images: candidates() pre-filters by rule (every family correct on clean, each family's class-map
IoU near its own median, object of moderate size; skin sets: map stability near the median), then
EXAMPLES fixes the legible pick from the contact sheet (2026-10-21).
Outputs: figures/rq3/<name>.pdf + <name>.png (low-res preview).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

import exp_common as C
import figures as FG

FIGDIR = C.REPO / "figures" / "rq3"
FIGDIR.mkdir(parents=True, exist_ok=True)
CORR_LABEL = {"motion_blur": "Motion Blur", "gaussian_noise": "Gaussian Noise", "jpeg_compression": "JPEG Compression",
              "fog": "Fog", "random_pixel_dropout": "Random Pixel Dropout", "salt_and_pepper": "Salt \\& Pepper",
              "sparse_random_occlusion": "Sparse Occlusion", "patch_masking": "Patch Masking",
              "row_column_dropout": "Row/Column Dropout", "structured_pixel_dropout": "Structured Dropout"}
FAM_LABEL = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "cfm": "CFM", "salfcbm": "SALF-CBM", "slcbm": "SL-CBM"}
MAP_LABEL = {"dcbm": "LeGrad", "lfcbm": "LeGrad", "pcbm": "LeGrad", "cfm": "native", "salfcbm": "native", "slcbm": "native"}
DS_LABEL = {"cub": "CUB", "imagenet": "ImageNet", "skincon": "SkinCon", "derm7pt": "Derm7pt"}
FIG_CORRS = ("gaussian_noise", "salt_and_pepper")


def thesis_rc() -> dict:
    """= _thesis_rc() of the genericity notebook (usetex if available, else STIX serif)."""
    base = {"axes.grid": False, "font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 9,
            "ytick.labelsize": 9, "legend.fontsize": 8, "figure.dpi": 120}
    try:
        with mpl.rc_context({"text.usetex": True, "font.family": "serif", "text.latex.preamble": r"\usepackage{lmodern}"}):
            f = mpl.figure.Figure(); f.text(0.5, 0.5, "x"); f.savefig(Path("/dev/null"), format="pdf")
        return {**base, "text.usetex": True, "font.family": "serif",
                "text.latex.preamble": r"\usepackage{lmodern}\usepackage{amsmath}\usepackage{amssymb}"}
    except Exception:
        return {**base, "text.usetex": False, "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                "mathtext.fontset": "stix"}


def texsafe(s) -> str:
    s = str(s)
    if not mpl.rcParams.get("text.usetex", False):
        return s
    for a, b in [("\\", r"\textbackslash "), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", r"\$"),
                 ("{", r"\{"), ("}", r"\}"), ("^", r"\^{}"), ("~", r"\~{}")]:
        s = s.replace(a, b)
    return s


def class_name(ds: str, i: int) -> str:
    c = C.meta(ds)["classes"][i]
    if ds == "imagenet":
        return json.loads((C.REPO / "data" / "imagenet_wnid_to_name.json").read_text())[c].split(",")[0]
    if ds == "cub":
        return c.split(".", 1)[1].replace("_", " ")
    return {"malignant": "malignant", "non_malignant": "non-malignant", "melanoma": "melanoma",
            "non_melanoma": "non-melanoma"}.get(c, c)


# ---------------------------------------------------------------- example selection
def candidates(ds: str, n: int = 24) -> list[int]:
    fams = FG.families(ds)
    ok = np.ones(len(C.meta(ds)["ids"]), bool)
    for f in fams:
        d = FG.load(ds, f, "clean")
        ok &= (d["pred"] == d["y"]).numpy()
    g = FG.gt(ds)
    if g is not None:
        frac = g["obj_mask"].float().mean((1, 2)).numpy()
        ok &= (frac > 0.12) & (frac < 0.6)
        from attribution import localization as L
        dev = []
        for f in fams:
            a = L.upsample(FG.load(ds, f, "clean")["class_map"].float()).clamp_min(0)
            a = a / a.flatten(1).max(1).values.clamp_min(1e-12)[:, None, None]
            m = g["obj_mask"].float()
            iou = ((a * m).sum((1, 2)) / torch.maximum(a, m).sum((1, 2))).numpy()
            r = iou.argsort().argsort() / len(iou)                     # percentile within the family
            dev.append(np.abs(r - 0.5))
        score = np.max(dev, 0)                                         # worst family's distance from its median
    else:
        dev = []
        for f in fams:
            a, b = FG.load(ds, f, "clean")["class_map"].float(), FG.load(ds, f, "gaussian_noise_s3")["class_map"].float()
            from attribution import localization as L
            rho = L.spearman(a.flatten(1), b.flatten(1)).numpy()
            dev.append(np.abs(rho.argsort().argsort() / len(rho) - 0.5))
        score = np.max(dev, 0)
    idx = np.flatnonzero(ok)
    return idx[np.argsort(score[idx])][:n].tolist()


def contact_sheet(ds: str, idx: list[int], path: Path) -> None:
    cols = 8
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.0 * cols, 2.2 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, idx):
        ax.imshow(C.pixels(ds, "clean")[i]); ax.set_title(f"{i}: {class_name(ds, i)[:22]}", fontsize=7)
    plt.tight_layout(); fig.savefig(path, dpi=70); plt.close(fig)


# ---------------------------------------------------------------- drawing
def _norm(m: torch.Tensor) -> np.ndarray:
    from attribution import localization as L
    u = L.upsample(m.float()[None])[0].numpy()
    return (u - u.min()) / max(u.max() - u.min(), 1e-12)


def _cell(ax, ds, cond, i, m=None, gt_line=True):
    """Input cells in colour; map cells as jet heatmap over the grayscale image (no hue clash)."""
    img = np.asarray(C.pixels(ds, cond)[i])
    if m is None:
        ax.imshow(img, interpolation="lanczos")
    else:
        gray = img @ np.array([0.299, 0.587, 0.114])
        ax.imshow(gray, cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
        ax.imshow(_norm(m), cmap="jet", alpha=0.5, vmin=0, vmax=1, interpolation="bilinear")
        if gt_line:
            g = FG.gt(ds)
            if g is not None and "boxes" in g:
                for x0, y0, x1, y1 in g["boxes"][i].numpy():
                    ax.add_patch(mpl.patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="w", lw=0.9, ls="--"))
            elif g is not None:
                ax.contour(g["obj_mask"][i].numpy().astype(float), levels=[0.5], colors="w", linewidths=0.8)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def _pretty(s: str) -> str:
    """Display form of attribute-style names: has_wing_color::brown -> wing color: brown,
    AtypicalPigmentNetwork -> Atypical Pigment Network, White(Hypopigmentation) -> White (Hypopigmentation)."""
    s = re.sub(r"^has_", "", str(s)).replace("::", ": ").replace("_-_", "-").replace("_", " ")
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    return re.sub(r"(?<=\S)\(", " (", re.sub(r"\s+", " ", s)).strip()


def _wrap(s: str, n: int = 18, lines: int = 2) -> str:
    """Concept label word-wrapped at about n characters per line, at most `lines` lines;
    words longer than n are hyphen-split rather than cut, "…" only if the text still does not fit."""
    words = []
    for w in _pretty(s).split():
        while len(w) > n:
            words.append(w[: n - 1] + "-"); w = w[n - 1:]
        words.append(w)
    out, cur = [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > n:
            out.append(cur); cur = w
        else:
            cur = f"{cur} {w}".strip()
    out.append(cur)
    if len(out) > lines:
        out = out[:lines]; out[-1] = out[-1][: n - 1] + "…"
    return "\n".join(out)


def _pred_mark(ds, fam, cond, i) -> str:
    d = FG.load(ds, fam, cond)
    return r"$\checkmark$" if bool(d["pred"][i] == d["y"][i]) else r"$\times$"


def save(fig, name: str) -> Path:
    fig.savefig(FIGDIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIGDIR / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=100)
    plt.close(fig)
    return FIGDIR / f"{name}.png"


def _crop_cell(ax, crop):
    """DCBM centroid row: nearest training crop, letterboxed in the square cell."""
    ax.imshow(crop, interpolation="lanczos")
    ax.set_box_aspect(1); ax.set_facecolor("0.92")
    h, w = crop.shape[:2]; s = max(h, w) / 2
    ax.set_xlim(w / 2 - s, w / 2 + s); ax.set_ylim(h / 2 + s, h / 2 - s)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def overview(ds: str, fam: str, i: int, sev: int = 3, act: bool = False) -> Path:
    """act=True: top-5 by activation (appendix) instead of contribution.
    DCBM (the only image-based concept bank) gets a first row with each concept's centroid crop."""
    conds = ["clean"] + [f"{c}_s{sev}" for c in FIG_CORRS]
    key, sel = ("maps_act", "concepts_act") if act else ("maps", "concepts")
    ks = [int(k) for k in FG.load(ds, fam, "clean")[sel][i]]
    raw = [FG.concept_names(ds, fam)[k] for k in ks]
    if fam == "dcbm":   # vocab names can repeat: centroid id only on repeated names
        raw = [f"{w} (c{k})" if raw.count(w) > 1 else w for w, k in zip(raw, ks)]
    names = [texsafe(_wrap(w, 18)) for w in raw]
    crops = [FG.centroid_crop(ds, k) for k in ks] if fam == "dcbm" else []
    top = int(bool(crops) and all(c is not None for c in crops))
    with mpl.rc_context(thesis_rc()):
        fig, axes = plt.subplots(3 + top, 7, figsize=(12.6, 6.0 + 2.0 * top), gridspec_kw={"wspace": 0.04, "hspace": 0.06})
        if top:
            for j in (0, 6):
                axes[0, j].axis("off")
            for j, c in enumerate(crops):
                _crop_cell(axes[0, 1 + j], c)
            axes[0, 0].text(0.95, 0.5, "concept\ncentroid\n(nearest crop)", transform=axes[0, 0].transAxes,
                            ha="right", va="center", fontsize=11)
        for r, cond in enumerate(conds, start=top):
            d = FG.load(ds, fam, cond)
            _cell(axes[r, 0], ds, cond, i)
            for j in range(5):
                _cell(axes[r, 1 + j], ds, cond, i, d[key][i, j])
            _cell(axes[r, 6], ds, cond, i, d["class_map"][i])
            lab = "Clean" if cond == "clean" else f"{CORR_LABEL[cond.rsplit('_s', 1)[0]]}\nseverity {sev}"
            axes[r, 0].set_ylabel(lab, fontsize=11)
            axes[r, 6].text(1.04, 0.5, f"pred {_pred_mark(ds, fam, cond, i)}", transform=axes[r, 6].transAxes,
                            rotation=0, va="center", ha="left", fontsize=11)
        for j, t in enumerate(["input"] + names + ["class map"]):
            axes[0, j].set_title(t if not top or 0 < j < 6 else "", fontsize=10, linespacing=0.95)
        if top:
            axes[1, 0].set_title("input", fontsize=10); axes[1, 6].set_title("class map", fontsize=10)
        fig.suptitle(f"{FAM_LABEL[fam]} ({MAP_LABEL[fam]}) · {DS_LABEL[ds]} · {texsafe(class_name(ds, i))}",
                     fontsize=13, y=1.0)
        return save(fig, f"rq2_{ds}_{fam}_overview{'_act' if act else ''}")


def severity(ds: str, fam: str, i: int) -> Path:
    k0 = int(FG.load(ds, fam, "clean")["concepts"][i, 0])
    with mpl.rc_context(thesis_rc()):
        fig, axes = plt.subplots(2 * len(FIG_CORRS), 7, figsize=(12.6, 7.8), gridspec_kw={"wspace": 0.04, "hspace": 0.06})
        for b, corr in enumerate(FIG_CORRS):
            conds = ["clean"] + [f"{corr}_s{s}" for s in range(1, 6)]
            for r, key in enumerate(("class_map", "maps")):
                row = 2 * b + r
                _cell(axes[row, 0], ds, "clean", i)
                for c, cond in enumerate(conds):
                    d = FG.load(ds, fam, cond)
                    _cell(axes[row, 1 + c], ds, cond, i, d[key][i] if key == "class_map" else d[key][i, 0])
                    if r == 0 and b == 0:
                        axes[row, 1 + c].set_title(("clean" if c == 0 else f"severity {c}") + f" {_pred_mark(ds, fam, cond, i)}", fontsize=11)
                what = "class map" if key == "class_map" else texsafe(_wrap("top-1: " + _pretty(FG.concept_names(ds, fam)[k0]), 20))
                axes[row, 0].set_ylabel(f"{CORR_LABEL[corr]}\n{what}", fontsize=10)
        axes[0, 0].set_title("input", fontsize=11)
        fig.suptitle(f"{FAM_LABEL[fam]} ({MAP_LABEL[fam]}) · {DS_LABEL[ds]} · {texsafe(class_name(ds, i))}",
                     fontsize=13, y=1.0)
        return save(fig, f"rq2_{ds}_{fam}_severity")


# Legible pick from the rule-based candidates (contact sheets, 2026-10-21). Index = position in the
# RQ2 population (C.meta(ds)["ids"]).
EXAMPLES = {"cub": 208,        # Cardinal
            "imagenet": 162,   # beagle
            "skincon": 88,     # malignant, single ulcerated lesion
            "derm7pt": 39}     # non-melanoma, centred pigmented lesion


def make_all(ds: str) -> dict:
    i = EXAMPLES[ds]
    return {f: (overview(ds, f, i), severity(ds, f, i), overview(ds, f, i, act=True)) for f in FG.families(ds)}

#!/usr/bin/env python
"""Ch 6 per-image galleries, CUB and Derm7pt (added 2026-11-08).

One image, six rows (DCBM, LF-CBM, PCBM, CFM, SALF-CBM, SL-CBM), seven columns:
  (1) clean input + prediction, (2) clean top-1 concept map (direction A slot 0 of maps/clean.pt),
  (3) corrupted input + prediction, (4) corrupted top-1 by contribution to the predicted class (direction B slot 0
  of maps_corrupted/<cell>.pt), (5) the same clean top-1 concept on the corrupted image (direction A slot 0 of
  maps/<cell>.pt) [columns 4/5 swapped 2026-11-09, author], (6) clean class map (maps/clean.pt; = predicted class on a clean-correct image),
  (7) corrupted class map of the predicted class (maps_corrupted/<cell>.pt; the direction A file holds the
  true-class map). Maps: ReLU, per-map max, bilinear to 224, jet alpha 0.5 over grayscale (= paper_figures._cell);
  object / pseudo-lesion mask contour in white; DCBM concept cells carry the centroid's nearest training crop
  (R/B flipped back, figures.centroid_crop).

Image rule (author 2026-11-08): clean-correct for all six models, reference mask present; top-1 concept changes
between clean and the cell for the required models (CUB: DCBM, LF-CBM, PCBM; Derm7pt: DCBM, LF-CBM, the eight-concept
PCBM / SL-CBM are drawn even if they keep their top-1 and flagged in the report); prediction flips for at least one
model and stays correct for at least one. Among the candidates the largest clean class-map object sAUC averaged over
the six models (compute_metrics.obj_sauc_per_image, fixed negatives); Derm7pt additionally needs SAM2 predicted mask IoU
>= 0.7 (MIN_MASK_IOU). Derm7pt cell (--cond auto) = the severity-3
cell with the most top-1 changes summed over the six models.

    python ch6_gallery.py --dataset cub                               # -> figures/ch6_gallery_cub.pdf
    python ch6_gallery.py --dataset cub --image 208 --name ch6_gallery_cub_cardinal
    python ch6_gallery.py --dataset derm7pt --cond auto               # after the Derm7pt direction B pass
CPU, main env. Never overwrites an existing PDF unless --force.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import exp_common as C  # noqa: E402
import compute_metrics as CM  # noqa: E402
import figures as FG  # noqa: E402
import paper_figures as PF  # noqa: E402

FAMS = ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"]
REQUIRED = {"cub": ["dcbm", "lfcbm", "pcbm"], "derm7pt": ["dcbm", "lfcbm"]}
# Derm7pt only (2026-11-09): the SAM2 pseudo-mask must have predicted IoU >= 0.7 (drops 12 of 310 kept masks). Without it
# the rule picked case0371, whose kept mask (area 3.4 %, predicted IoU 0.53) traces a hair, not the lesion; the
# max-sAUC tie-break favours such masks. CUB masks are annotations (no pred_iou), unaffected.
MIN_MASK_IOU = {"cub": None, "derm7pt": 0.7}
SEV3 = ["motion_blur", "gaussian_noise", "jpeg_compression", "fog", "random_pixel_dropout", "salt_and_pepper",
        "sparse_random_occlusion", "patch_masking", "row_column_dropout", "structured_pixel_dropout"]
FIGDIR = C.REPO / "figures"
CM_TO_IN = 1 / 2.54


def load_b(ds: str, fam: str, cond: str) -> dict:
    return torch.load(C.HERE / ds / fam / "maps_corrupted" / f"{cond}.pt", map_location="cpu")


def top1_change(ds: str, fam: str, cond: str) -> np.ndarray:
    return (FG.load(ds, fam, "clean")["concepts"][:, 0] != load_b(ds, fam, cond)["concepts"][:, 0]).numpy()


def auto_cond(ds: str) -> tuple[str, dict]:
    tot = {}
    for c in SEV3:
        cell = f"{c}_s3"
        if all((C.HERE / ds / f / "maps_corrupted" / f"{cell}.pt").exists() for f in FAMS):
            tot[cell] = int(sum(top1_change(ds, f, cell).sum() for f in FAMS))
    assert tot, f"no complete direction B severity-3 cell for {ds}"
    return max(tot, key=tot.get), tot


def clean_class_sauc(ds: str) -> np.ndarray:
    """[n, 6] per-image object sAUC of the clean class map (NaN where the reference mask is empty / excluded)."""
    gt = CM.load_gt_sauc(ds)
    neg = gt["_sauc_neg"]
    ok = neg["ok"].numpy()
    out = np.full((len(ok), len(FAMS)), np.nan)
    for j, f in enumerate(FAMS):
        out[ok, j] = CM.obj_sauc_per_image(FG.load(ds, f, "clean")["class_map"], gt, neg).numpy()
    return out


def select(ds: str, cond: str) -> tuple[int | None, dict]:
    n = len(C.meta(ds)["ids"])
    ok = np.ones(n, bool)
    for f in FAMS:
        d = FG.load(ds, f, "clean")
        ok &= (d["pred"] == d["y"]).numpy()
    n_clean_ok = int(ok.sum())
    g = FG.gt(ds)
    ok &= g["obj_mask"].flatten(1).any(1).numpy()
    if "ok" in g:
        ok &= g["ok"].numpy().astype(bool)
    n_mask_low = None
    if MIN_MASK_IOU.get(ds) is not None and "pred_iou" in g:   # Derm7pt: drop low-confidence SAM2 pseudo-masks (2026-11-09)
        low = g["pred_iou"].numpy() < MIN_MASK_IOU[ds]
        n_mask_low = int((ok & low).sum())
        ok &= ~low
    chg ={f: top1_change(ds, f, cond) for f in FAMS}
    for f in REQUIRED[ds]:
        ok &= chg[f]
    corr_ok = np.stack([(FG.load(ds, f, cond)["pred"] == FG.load(ds, f, cond)["y"]).numpy() for f in FAMS], 1)
    ok &= (~corr_ok).any(1) & corr_ok.any(1)
    sauc = clean_class_sauc(ds).mean(1)
    idx = np.flatnonzero(ok)
    best = int(idx[np.nanargmax(sauc[idx])]) if len(idx) else None
    rep = {"dataset": ds, "cond": cond, "n_images": n, "n_clean_correct_all6": n_clean_ok,
           "required_top1_change": REQUIRED[ds], "n_candidates": int(len(idx)),
           **({"min_mask_pred_iou": MIN_MASK_IOU[ds], "n_dropped_low_mask_iou": n_mask_low} if n_mask_low is not None else {}),
           "top1_change_share": {f: float(chg[f].mean()) for f in FAMS},
           "top1_change_share_clean_correct_own": {f: float(chg[f][(FG.load(ds, f, 'clean')['pred'] == FG.load(ds, f, 'clean')['y']).numpy()].mean()) for f in FAMS},
           "corrupted_acc": {f: float(corr_ok[:, j].mean()) for j, f in enumerate(FAMS)},
           "top_candidates": [(int(i), float(sauc[i])) for i in idx[np.argsort(-sauc[idx])][:10]]}
    return best, rep


def image_report(ds: str, cond: str, i: int) -> dict:
    sauc = clean_class_sauc(ds)[i]
    r = {"image": i, "id": C.meta(ds)["ids"][i], "class": PF.class_name(ds, i),
         "clean_class_sauc_mean": float(np.nanmean(sauc)), "clean_class_sauc": dict(zip(FAMS, map(float, sauc)))}
    for f in FAMS:
        A0, A1, B = FG.load(ds, f, "clean"), FG.load(ds, f, cond), load_b(ds, f, cond)
        names = FG.concept_names(ds, f)
        r[f] = {"clean_correct": bool(A0["pred"][i] == A0["y"][i]), "corrupted_correct": bool(A1["pred"][i] == A1["y"][i]),
                "corrupted_pred": PF.class_name(ds, i) if A1["pred"][i] == A1["y"][i] else _cls(ds, int(A1["pred"][i])),
                "clean_top1": names[int(A0["concepts"][i, 0])], "corrupted_top1": names[int(B["concepts"][i, 0])],
                "top1_changed": bool(A0["concepts"][i, 0] != B["concepts"][i, 0]),
                "clean_top1_in_corrupted_top5": bool(int(A0["concepts"][i, 0]) in B["concepts"][i].tolist())}
    r["flip_models"] = [f for f in FAMS if not r[f]["corrupted_correct"]]
    r["kept_top1_models"] = [f for f in FAMS if not r[f]["top1_changed"]]
    return r


def _cls(ds: str, c: int) -> str:
    """Class name of class index c (meta classes are per image; recover the name from an image of that class)."""
    M = C.meta(ds)
    y = M["y"]["dcbm"]
    j = next((k for k, v in enumerate(y) if v == c), None)
    if j is None:
        return f"class {c}"
    return PF.class_name(ds, j)


# ---------------------------------------------------------------- drawing
def _map(m: torch.Tensor) -> np.ndarray:
    u = torch.nn.functional.interpolate(m.float().clamp_min(0)[None, None], size=(224, 224), mode="bilinear",
                                        align_corners=False)[0, 0]
    return (u / u.max().clamp_min(1e-12)).numpy()


def cell(ax, ds, cond, i, m=None):
    img = np.asarray(C.pixels(ds, cond)[i])
    if m is None:
        ax.imshow(img, interpolation="lanczos")
    else:
        ax.imshow(img @ np.array([0.299, 0.587, 0.114]), cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
        ax.imshow(_map(m), cmap="jet", alpha=0.5, vmin=0, vmax=1, interpolation="bilinear")
        ax.contour(FG.gt(ds)["obj_mask"][i].numpy().astype(float), levels=[0.5], colors="w", linewidths=0.7)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def crop_inset(ax, crop):
    ins = ax.inset_axes([0.62, 0.62, 0.38, 0.38])
    PF._crop_cell(ins, crop)
    for sp in ins.spines.values():
        sp.set_visible(True); sp.set_color("w"); sp.set_linewidth(0.8)


def mark(ok: bool) -> str:
    return r"$\checkmark$" if ok else r"$\times$"


CORR_TEXT = {"motion_blur": "motion blur", "gaussian_noise": "Gaussian noise", "jpeg_compression": "JPEG compression",
             "fog": "fog", "random_pixel_dropout": "random pixel dropout", "salt_and_pepper": "salt-and-pepper noise",
             "sparse_random_occlusion": "sparse random occlusion", "patch_masking": "patch masking",
             "row_column_dropout": "row/column dropout", "structured_pixel_dropout": "structured pixel dropout"}
FS_IN, FS_HEAD = 6.8, 8.3                     # in-panel text regular; headers / row labels bold, +1.5 pt


def _bold(s: str) -> str:
    if matplotlib.rcParams.get("text.usetex", False):
        return "\n".join(r"\textbf{" + t + "}" for t in s.split("\n"))
    return s


def render(ds: str, cond: str, i: int, path: Path, width_cm: float = 15.0) -> None:
    """Revision 2026-11-09 (author feedback): bold capitalized headers / row labels (+1.5 pt), columns
    4 = corrupted top-1 (direction B) and 5 = clean top-1 on corrupted (direction A), tight grid, corruption named
    in a super-title."""
    corr, sev = cond.rsplit("_s", 1)
    heads = ["Clean\ninput", "Clean\ntop-1", "Corrupted\ninput", "Corrupted\ntop-1", "Clean top-1\non corrupted",
             "Clean\nclass map", "Corrupted\nclass map"]
    ncol, nrow = 7, len(FAMS)
    lab = lambda s, n=15: PF.texsafe(PF._wrap(s, n, 3))   # noqa: E731
    rows = []
    for fam in FAMS:
        A0, A1, B = FG.load(ds, fam, "clean"), FG.load(ds, fam, cond), load_b(ds, fam, cond)
        names = list(FG.concept_names(ds, fam))
        k0, k1 = int(A0["concepts"][i, 0]), int(B["concepts"][i, 0])
        if fam == "dcbm" and k0 != k1 and names[k0] == names[k1]:          # repeated open-vocab label
            names[k0], names[k1] = f"{names[k0]} (c{k0})", f"{names[k1]} (c{k1})"
        ok0, ok1 = bool(A0["pred"][i] == A0["y"][i]), bool(A1["pred"][i] == A1["y"][i])
        p0 = PF.class_name(ds, i) if ok0 else _cls(ds, int(A0["pred"][i]))
        p1 = PF.class_name(ds, i) if ok1 else _cls(ds, int(A1["pred"][i]))
        rows.append(dict(fam=fam, A0=A0, A1=A1, B=B, k0=k0, k1=k1,
                         lab={0: lab(p0, 12) + " " + mark(ok0), 2: lab(p1, 12) + " " + mark(ok1),
                              1: lab(names[k0]), 3: lab(names[k1]), 4: lab(names[k0])}))
    nlines = max(t.count("\n") + 1 for r in rows for t in r["lab"].values())
    left, right, wsp = 0.066, 0.998, 0.035
    w = width_cm * CM_TO_IN
    cellw = w * (right - left) / (ncol + (ncol - 1) * wsp)
    gap = (nlines * FS_IN * 0.92 + 3.0) / 72                              # label block + small pad, inches
    top_pad, bot_pad = 0.42, gap
    h = nrow * cellw + (nrow - 1) * gap + top_pad + bot_pad
    with matplotlib.rc_context({**PF.thesis_rc(), "font.size": FS_IN}):
        fig, axes = plt.subplots(nrow, ncol, figsize=(w, h))
        fig.subplots_adjust(left=left, right=right, top=1 - top_pad / h, bottom=bot_pad / h, wspace=wsp,
                            hspace=gap / cellw)
        for r, R in enumerate(rows):
            fam, A0, A1, B, k0, k1 = R["fam"], R["A0"], R["A1"], R["B"], R["k0"], R["k1"]
            ax = axes[r]
            cell(ax[0], ds, "clean", i)
            cell(ax[1], ds, "clean", i, A0["maps"][i, 0])
            cell(ax[2], ds, cond, i)
            cell(ax[3], ds, cond, i, B["maps"][i, 0])
            cell(ax[4], ds, cond, i, A1["maps"][i, 0])
            cell(ax[5], ds, "clean", i, A0["class_map"][i])
            cell(ax[6], ds, cond, i, B["class_map"][i])
            for j, t in R["lab"].items():
                ax[j].set_xlabel(t, labelpad=1.0, linespacing=0.88, va="top", fontsize=FS_IN,
                                 color="0.45" if (j == 3 and k1 == k0) else "black")
            if fam == "dcbm":
                for j, k in ((1, k0), (3, k1), (4, k0)):
                    c = FG.centroid_crop(ds, k)
                    if c is not None:
                        crop_inset(ax[j], c)
            ax[0].set_ylabel(_bold(f"{PF.FAM_LABEL[fam]}\n({PF.MAP_LABEL[fam]})"), fontsize=FS_HEAD, labelpad=2,
                             linespacing=0.95)
        for j, t in enumerate(heads):
            axes[0, j].set_title(_bold(t), fontsize=FS_HEAD, linespacing=0.9, pad=2.0)
        ct = CORR_TEXT[corr]
        fig.suptitle(_bold(f"{ct[0].upper()}{ct[1:]}, severity {sev}"), fontsize=FS_HEAD,
                     x=(left + right) / 2, y=1 - 0.02 / h, va="top")
        fig.savefig(path, pad_inches=0.0)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("cub", "derm7pt"))
    ap.add_argument("--cond", default="salt_and_pepper_s3", help="cell; `auto` = most top-1 changes (severity 3)")
    ap.add_argument("--image", type=int, default=None, help="population index; default = selection rule")
    ap.add_argument("--name", default=None, help="output basename in figures (default ch6_gallery_<ds>)")
    ap.add_argument("--out-dir", default=str(FIGDIR))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ds = a.dataset
    rep = {}
    if a.cond == "auto":
        a.cond, rep["cond_top1_changes_sum6"] = auto_cond(ds)
    i, sel = select(ds, a.cond)
    rep["selection"] = sel
    if a.image is not None:
        i = a.image
    assert i is not None, "no candidate image"
    rep["chosen"] = image_report(ds, a.cond, i)
    path = Path(a.out_dir) / f"{a.name or 'ch6_gallery_' + ds}.pdf"
    if path.exists() and not a.force:
        print(f"[skip] {path} exists (use --force)")
    else:
        render(ds, a.cond, i, path)
        print(f"[wrote] {path}")
    rp = C.HERE / "fig" / f"{path.stem}_report.json"
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    print(f"[report] {rp}")


if __name__ == "__main__":
    main()

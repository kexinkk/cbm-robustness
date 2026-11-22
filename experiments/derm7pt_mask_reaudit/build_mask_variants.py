#!/usr/bin/env python
"""Derm7pt mask re-audit, Part 2 + mask variants for Part 3 (added 2026-11-15). CPU, under a minute.

Otsu lesion estimate independent of SAM2: darkness = 255 - mean(R, G, B) on the Ch 6 clean frame
(224, uint8), Otsu threshold computed on the central 80 % of the frame (rows / cols 22..201), estimate =
darkness > threshold inside that central region, largest 8-connected component, holes filled.
Per image: IoU(SAM2, Otsu), under-coverage = |Otsu \ SAM2| / |Otsu|, over-coverage = |SAM2 \ Otsu| / |SAM2|.
SAM2 mask = masks.pt `mask` (= gt.pt obj_mask_raw; = obj_mask on the 310 kept images).
The estimate is a proxy (fails on light lesions and dark skin); the visual audit of the sheets is the reference.

Mask variants (Part 3): dil12 / dil24 = binary dilation of the SAM2 mask with a square structuring element
of side 2r+1 (scipy.ndimage.binary_dilation, border value 0), union = SAM2 OR Otsu estimate.

Writes mask_variants.pt {ids, ok, sam2, otsu, dil12, dil24, union [395,224,224] bool, ...}, proxy.json,
proxy_summary.md, audit_template.csv (empty `visual` column for the main thread).

    python build_mask_variants.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy import ndimage
from skimage.filters import threshold_otsu

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
Q = [10, 25, 50, 75, 90]


def central_slice(n: int, frac: float) -> slice:
    """Pixels whose centre lies in the central `frac` of [0, n]: 22..201 for n = 224, frac = 0.8."""
    lo = (1 - frac) / 2 * n
    return slice(int(np.ceil(lo - 0.5)), int(np.floor(n - lo - 0.5)) + 1)


def otsu_estimate(img: np.ndarray, cs: slice) -> tuple[np.ndarray, float]:
    dark = 255.0 - img.astype(np.float64).mean(-1)
    thr = float(threshold_otsu(dark[cs, cs]))
    fg = np.zeros(dark.shape, bool)
    fg[cs, cs] = dark[cs, cs] > thr
    lab, n = ndimage.label(fg, structure=np.ones((3, 3), bool))
    if n == 0:
        return fg, thr
    sizes = ndimage.sum(fg, lab, index=np.arange(1, n + 1))
    return ndimage.binary_fill_holes(lab == (1 + int(np.argmax(sizes)))), thr


def dilate(m: np.ndarray, r: int) -> np.ndarray:
    """m [n,H,W] bool; 2-D square (2r+1)x(2r+1) per image (depth-1 structuring element along n)."""
    return ndimage.binary_dilation(m, structure=np.ones((1, 2 * r + 1, 2 * r + 1), bool))


def qs(v: np.ndarray) -> dict:
    v = v[~np.isnan(v)]
    return {f"q{q}": float(np.percentile(v, q)) for q in Q} | {"mean": float(v.mean()), "n": int(len(v))}


def main() -> None:
    meta = json.loads((REPO / CFG["meta"]).read_text())
    ms = torch.load(REPO / CFG["masks"], weights_only=False)
    gt = torch.load(REPO / CFG["gt"], weights_only=False)
    assert ms["ids"] == gt["ids"] == meta["ids"]
    sam = ms["mask"].numpy()
    assert (sam == gt["obj_mask_raw"].numpy()).all()
    ok = gt["ok"].numpy()
    assert int(ok.sum()) == CFG["population"]
    assert (gt["obj_mask"].numpy()[ok] == sam[ok]).all()
    px = np.load(REPO / CFG["pixels"], mmap_mode="r")
    n = len(meta["ids"])
    cs = central_slice(224, CFG["otsu"]["central_fraction"])
    assert (cs.start, cs.stop) == (22, 202), cs

    otsu, thr = np.zeros_like(sam), np.zeros(n)
    for i in range(n):
        otsu[i], thr[i] = otsu_estimate(np.asarray(px[i]), cs)
    var = {"sam2": sam, "otsu": otsu}
    for v, c in CFG["mask_variants"].items():
        var[v] = dilate(sam, c["dilate_px"]) if "dilate_px" in c else (sam | otsu)
    inter = (sam & otsu).sum((1, 2)).astype(float)
    a_s, a_o = sam.sum((1, 2)).astype(float), otsu.sum((1, 2)).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = inter / (a_s + a_o - inter)
        under = (a_o - inter) / a_o
        over = (a_s - inter) / a_s
    y = np.array(meta["y"]["dcbm"])

    torch.save({"ids": meta["ids"], "ok": torch.from_numpy(ok), **{k: torch.from_numpy(v) for k, v in var.items()},
                "otsu_threshold": torch.from_numpy(thr), "central_slice": [cs.start, cs.stop],
                "structuring_element": {k: f"square {2 * c['dilate_px'] + 1}x{2 * c['dilate_px'] + 1}"
                                        for k, c in CFG["mask_variants"].items() if "dilate_px" in c}},
               HERE / "mask_variants.pt")

    K = ok
    frame = 224 * 224
    bbox = {}
    for v in ["sam2", "dil12", "dil24", "union", "otsu"]:
        bf = []
        for i in np.where(K)[0]:
            r, c = np.where(var[v][i].any(1))[0], np.where(var[v][i].any(0))[0]
            bf.append((r.max() - r.min() + 1) * (c.max() - c.min() + 1) / frame)
        bbox[v] = float(np.mean(bf))
    thr_list = CFG["undercoverage_thresholds"]
    P = {"population": "kept (gt.pt ok)", "n": int(K.sum()), "n_melanoma": int((y[K] == 0).sum()),
         "otsu": CFG["otsu"], "central_slice": [cs.start, cs.stop],
         "iou": qs(iou[K]), "under_coverage": qs(under[K]), "over_coverage": qs(over[K]),
         "otsu_frac": qs(a_o[K] / frame), "sam2_frac": qs(a_s[K] / frame),
         "counts_under_gt": {str(t): {"all": int((under[K] > t).sum()), "melanoma": int((under[K & (y == 0)] > t).sum()),
                                      "other": int((under[K & (y == 1)] > t).sum())} for t in thr_list},
         "n_otsu_empty_kept": int((a_o[K] == 0).sum()),
         "mask_fraction_mean": {v: float(var[v][K].mean()) for v in ["sam2", "dil12", "dil24", "union", "otsu"]},
         "bbox_fraction_mean": bbox,
         "per_image": [{"idx": i, "id": meta["ids"][i], "ok": bool(ok[i]), "iou": float(iou[i]), "under": float(under[i]),
                        "over": float(over[i]), "otsu_frac": float(a_o[i] / frame), "otsu_threshold": float(thr[i])}
                       for i in range(n)]}
    (HERE / "proxy.json").write_text(json.dumps(P, indent=1))

    with open(HERE / "audit_template.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "case_id", "label", "frac", "pred_iou", "ok", "otsu_iou", "under_coverage", "over_coverage",
                    "otsu_frac", "visual"])
        for i in range(n):
            w.writerow([i, meta["ids"][i], meta["classes"][i], f"{float(ms['frac'][i]):.4f}", f"{float(ms['pred_iou'][i]):.4f}",
                        int(ok[i]), f"{iou[i]:.4f}", f"{under[i]:.4f}", f"{over[i]:.4f}", f"{a_o[i] / frame:.4f}", ""])

    def row(name, d):
        return f"| {name} | " + " | ".join(f"{d[f'q{q}']:.3f}" for q in Q) + f" | {d['mean']:.3f} |"
    L = ["# Derm7pt mask re-audit, Part 2: Otsu under-coverage proxy (2026-11-15)", "",
         "**Proxy, not ground truth.** Lesion estimate = Otsu on darkness 255 - mean RGB, central 80 % of the frame "
         "(rows/cols 22..201), largest 8-connected component, holes filled. Dark-pixel estimate fails on light lesions, "
         "dark skin, hair and dark vignetting; the visual audit (sheets/, audit_template.csv `visual`) is the reference.", "",
         f"Population: {P['n']} kept SAM2 masks ({P['n_melanoma']} melanoma). Per image: IoU(SAM2, Otsu); "
         "under-coverage = share of the Otsu estimate outside the SAM2 mask; over-coverage = share of the SAM2 mask "
         "outside the Otsu estimate (SAM2 pixels outside the central 80 % always count as over-coverage).", "",
         "| quantity | q10 | q25 | median | q75 | q90 | mean |", "|---|---|---|---|---|---|---|",
         row("IoU(SAM2, Otsu)", P["iou"]), row("under-coverage", P["under_coverage"]), row("over-coverage", P["over_coverage"]),
         row("SAM2 mask fraction", P["sam2_frac"]), row("Otsu estimate fraction", P["otsu_frac"]), "",
         "| under-coverage | kept images | melanoma | other |", "|---|---|---|---|"]
    for t in thr_list:
        c = P["counts_under_gt"][str(t)]
        L.append(f"| > {t} | {c['all']} / {P['n']} | {c['melanoma']} | {c['other']} |")
    L += ["", f"Kept images with an empty Otsu estimate: {P['n_otsu_empty_kept']}.", "",
          "## Mask fraction of the frame, mean over the 310 kept images (Part 3 variants)", "",
          "| variant | mask fraction | bounding-box fraction (condition d) |", "|---|---|---|"]
    for v in ["sam2", "dil12", "dil24", "union", "otsu"]:
        L.append(f"| {v} | {P['mask_fraction_mean'][v]:.3f} | {P['bbox_fraction_mean'][v]:.3f} |")
    top = sorted([p for p in P["per_image"] if p["ok"]], key=lambda p: -p["under"])[:20]
    L += ["", "## Twenty kept images with the highest under-coverage", "", "| idx | id | label | under | IoU | over | Otsu frac |",
          "|---|---|---|---|---|---|---|"]
    for p in top:
        L.append(f"| {p['idx']} | {p['id']} | {meta['classes'][p['idx']]} | {p['under']:.3f} | {p['iou']:.3f} | {p['over']:.3f} | {p['otsu_frac']:.3f} |")
    (HERE / "proxy_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Skin corruption calibration check (E15, added 2026-10-30). CPU, no CLIP.

PSNR / SSIM (data_range=255, channel_axis=2; the CUB metric functions, imported from
experiments/cub_corruption_calibration/run.py) between clean and corrupted uint8 pixels of the cached
SkinCon / Derm7pt cells, 10 corruptions x 5 severities, on a 500-image label-stratified test subset
(Derm7pt test = 395 images -> all). Pixels come from data/concept_localization_px/<ds>/ (the exact cell
inputs, full test split; same corruptor + PYTHONHASHSEED=0 seeds as the RQ1 cells). No re-tuning.

Corridor test (operational form of the CUB acceptance rule of cub_corruption_calibration:
"all 10 in-corridor; sensor P5~11-13, natural match ImageNet Hendrycks"):
  sensor   sev1 PSNR in [22, 28], sev5 PSNR in [11, 14], PSNR non-increasing in severity (tol 0.1 dB)
  natural  (fixed Hendrycks-ImageNet params) every severity within +-3 dB of the CUB cell, non-increasing
  SSIM     reported beside CUB; |dSSIM| > 0.15 vs the CUB cell is listed as a flag (CUB itself was accepted
           with sev5 SSIM 0.09-0.75, so SSIM is not a pass/fail criterion)

    python experiments/skin_corruption_calibration/run.py
Writes calibration.json + calibration.md (skip-if-exists per dataset inside calibration.json).
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CFG = yaml.safe_load((HERE / "config.yaml").read_text())

_spec = importlib.util.spec_from_file_location("cub_calib", REPO / "experiments" / "cub_corruption_calibration" / "run.py")
cub_calib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cub_calib)

NATURAL = ["motion_blur", "gaussian_noise", "jpeg_compression", "fog"]
SENSOR = ["random_pixel_dropout", "salt_and_pepper", "sparse_random_occlusion", "patch_masking",
          "row_column_dropout", "structured_pixel_dropout"]
CORRS = NATURAL + SENSOR
SEVS = CFG["severities"]
DS_LABEL = {"skincon": "SkinCon", "derm7pt": "Derm7pt", "cub": "CUB"}


def proportional_subset(labels: list[str], total: int, seed: int) -> np.ndarray:
    """Label-stratified subset with proportional allocation (largest remainder); all if total >= n."""
    labels = np.asarray(labels)
    if total >= len(labels):
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    cls, cnt = np.unique(labels, return_counts=True)
    quota = cnt * total / len(labels)
    k = np.floor(quota).astype(int)
    for j in np.argsort(-(quota - k))[: total - k.sum()]:
        k[j] += 1
    out = [rng.choice(np.flatnonzero(labels == c), size=kk, replace=False) for c, kk in zip(cls, k)]
    return np.sort(np.concatenate(out))


def run_dataset(ds: str) -> dict:
    px = REPO / CFG["px_root"] / ds
    meta = json.loads((px / "meta.json").read_text())
    idx = proportional_subset(meta["classes"], CFG["subset_size"], CFG["seed"])
    clean = np.ascontiguousarray(np.load(px / "clean.npy", mmap_mode="r")[idx])
    labels, counts = np.unique(np.asarray(meta["classes"])[idx], return_counts=True)
    print(f"[{ds}] n={len(idx)} of {len(meta['ids'])} test, labels {dict(zip(labels.tolist(), counts.tolist()))}", flush=True)
    res = {}
    for c in CORRS:
        res[c] = {}
        for s in SEVS:
            corr = np.ascontiguousarray(np.load(px / f"{c}_s{s}.npy", mmap_mode="r")[idx])
            p, q = cub_calib.psnr_ssim_per_image(clean, corr)
            res[c][f"severity_{s}"] = cub_calib.aggregate(p, q)
            print(f"  {ds}/{c:26s} s{s}: psnr={p[np.isfinite(p)].mean():.2f}  ssim={q.mean():.3f}", flush=True)
    return {"n_subset": int(len(idx)), "n_test": len(meta["ids"]),
            "label_counts": dict(zip(labels.tolist(), counts.tolist())),
            "subset_ids": [meta["ids"][i] for i in idx], "corruptions": res}


def check(res: dict, cub: dict) -> list[str]:
    """-> list of exception strings (empty = every cell in corridor)."""
    k = CFG["corridor"]
    exc = []
    for c in CORRS:
        P = [res[c][f"severity_{s}"]["psnr_mean"] for s in SEVS]
        Q = [res[c][f"severity_{s}"]["ssim_mean"] for s in SEVS]
        Pc = [cub[c][f"severity_{s}"]["psnr_mean"] for s in SEVS]
        Qc = [cub[c][f"severity_{s}"]["ssim_mean"] for s in SEVS]
        if any(P[i + 1] > P[i] + k["monotone_tol_db"] for i in range(len(P) - 1)):
            exc.append(f"{c}: PSNR not monotone ({' > '.join(f'{x:.1f}' for x in P)})")
        if c in SENSOR:
            lo, hi = k["sensor_sev1_psnr"]
            if not lo <= P[0] <= hi:
                exc.append(f"{c} s1: PSNR {P[0]:.1f} outside [{lo:g}, {hi:g}]")
            lo, hi = k["sensor_sev5_psnr"]
            if not lo <= P[-1] <= hi:
                exc.append(f"{c} s5: PSNR {P[-1]:.1f} outside [{lo:g}, {hi:g}]")
        else:
            for s, a, b in zip(SEVS, P, Pc):
                if abs(a - b) > k["natural_max_abs_dpsnr_vs_cub"]:
                    exc.append(f"{c} s{s}: PSNR {a:.1f} vs CUB {b:.1f} (d={a - b:+.1f} dB)")
        for s, a, b in zip(SEVS, Q, Qc):
            if abs(a - b) > k["ssim_flag_abs_dssim_vs_cub"]:
                exc.append(f"[SSIM flag] {c} s{s}: SSIM {a:.2f} vs CUB {b:.2f}")
    return exc


def fmt(v: dict, key: str, d: int) -> str:
    return f"{v[key + '_mean']:.{d}f}±{v[key + '_std']:.{d}f}"


def write_md(out: dict, cub: dict) -> None:
    L = ["# Skin corruption calibration check (E15, 2026-10-30)", "",
         "PSNR / SSIM vs clean (data_range=255, channel_axis=2), mean ± std per cell, on the exact cached cell pixels",
         "(`data/concept_localization_px/<ds>/`). CUB = `experiments/cub_corruption_calibration/summary.json` (500 imgs).",
         "Corridor rule (operational form of the CUB check): sensor sev1 PSNR 22–28, sev5 PSNR 11–14, monotone; natural",
         "(fixed Hendrycks-ImageNet params) within ±3 dB of the CUB cell at every severity, monotone. SSIM beside CUB;",
         "|ΔSSIM| > 0.15 is listed as a flag only (CUB itself passed with sev5 SSIM 0.09–0.75).", ""]
    for ds in CFG["datasets"]:
        r = out["datasets"][ds]
        L += [f"## {DS_LABEL[ds]} (n = {r['n_subset']} of {r['n_test']} test; labels {r['label_counts']})", "",
              "| corruption | " + " | ".join(f"s{s} PSNR | s{s} SSIM" for s in SEVS) + " |",
              "|---|" + "---:|" * (2 * len(SEVS))]
        for c in CORRS:
            row = [f"{fmt(r['corruptions'][c][f'severity_{s}'], 'psnr', 1)} ({cub[c][f'severity_{s}']['psnr_mean']:.1f}) | "
                   f"{fmt(r['corruptions'][c][f'severity_{s}'], 'ssim', 2)} ({cub[c][f'severity_{s}']['ssim_mean']:.2f})"
                   for s in SEVS]
            L.append(f"| {c} | " + " | ".join(row) + " |")
        L += ["", "Cells: skin mean±std (CUB mean).", "", f"**Verdict.** {r['verdict']}", ""]
        exc = r["exceptions"]
        if exc:
            L += ["Exceptions:", ""] + [f"- {e}" for e in exc] + [""]
    L += [f"CUB under the same rule: {out['cub_self_check']}", ""]
    (HERE / "calibration.md").write_text("\n".join(L))


def main() -> None:
    jp = HERE / "calibration.json"
    out = json.loads(jp.read_text()) if jp.exists() else {"datasets": {}}
    cub = json.loads((REPO / CFG["cub_reference"]).read_text())["datasets"]["cub"]["corruptions"]
    for ds in CFG["datasets"]:
        if ds in out["datasets"]:
            print(f"[skip] {ds} already in calibration.json", flush=True)
            continue
        t0 = time.time()
        r = run_dataset(ds)
        r["elapsed_s"] = round(time.time() - t0, 1)
        out["datasets"][ds] = r
        jp.write_text(json.dumps(out, indent=1))
    for ds in CFG["datasets"]:
        r = out["datasets"][ds]
        r["exceptions"] = check(r["corruptions"], cub)
        hard = [e for e in r["exceptions"] if not e.startswith("[SSIM")]
        nflag = len(r["exceptions"]) - len(hard)
        r["verdict"] = (f"All 50 {DS_LABEL[ds]} cells are in the PSNR corridor" if not hard else
                        f"{len(hard)} PSNR-corridor exception(s) on {DS_LABEL[ds]}") + \
                       (f"; {nflag} SSIM flag(s) vs CUB." if nflag else "; no SSIM flags vs CUB.")
    cub_exc = [e for e in check(cub, cub) if not e.startswith("[SSIM")]
    out["cub_self_check"] = "all 50 cells pass." if not cub_exc else "; ".join(cub_exc)
    out["config"] = CFG
    out["git_commit"] = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    out["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    jp.write_text(json.dumps(out, indent=1))
    write_md(out, cub)
    print((HERE / "calibration.md").read_text())


if __name__ == "__main__":
    main()

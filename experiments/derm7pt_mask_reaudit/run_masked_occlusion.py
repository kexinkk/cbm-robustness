#!/usr/bin/env python
"""Derm7pt mask re-audit, Part 3: lesion-occlusion conditions b / d / e with repaired masks (added 2026-11-15). GPU, about a minute per model.

Imports the spec-26 runner (experiments/derm7pt_lesion_occlusion/run_lesion_occlusion.py: scorer, occlude, run_cond,
metrics, auroc, boot_halfwidth) unchanged; only the orchestration is here. Same order as the spec-26 main: (a) on all
395 + reference gate, then the bootstrap resamples for the 310 kept images, so the resample indices equal the spec-26
ones. (a) on the 310 is recomputed and checked against the spec-26 results/<fam>.json (AUROC) and <fam>_raw.pt
(logits, top-3). Per variant (mask_variants.pt from build_mask_variants.py: dil12, dil24, union) the conditions
b / d / e run on the clean frame; retained share = (AUROC_x - 0.5) / (AUROC_a(lesion occlusion) - 0.5), Jaccard vs (a).

    python run_masked_occlusion.py --family dcbm [--smoke 40]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "derm7pt_lesion_occlusion"))
import run_lesion_occlusion as O  # noqa: E402  (spec-26 runner; imports concept_localization/common.py as O.C)

RCFG = yaml.safe_load((HERE / "config.yaml").read_text())
C = O.C


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=tuple(RCFG["families"]))
    ap.add_argument("--smoke", type=int, default=0, help="first n/2 melanoma + n/2 other kept images; writes results_smoke/")
    ap.add_argument("--mask-variants", nargs="+", default=list(RCFG["mask_variants"]))
    a = ap.parse_args()
    fam, t_start = a.family, time.time()
    torch.manual_seed(O.CFG["seed"]); np.random.seed(O.CFG["seed"])
    assert RCFG["seed"] == O.CFG["seed"] == O.CFG["bootstrap"]["seed"]
    M = C.meta(O.DS)
    y_all = np.array(M["y"][fam])
    gt = torch.load(REPO / RCFG["gt"], weights_only=False)
    MV = torch.load(HERE / "mask_variants.pt", weights_only=False)
    assert gt["ids"] == M["ids"] == MV["ids"]
    ok = gt["ok"].numpy()
    assert (MV["ok"].numpy() == ok).all() and int(ok.sum()) == RCFG["population"]
    mask_all = gt["obj_mask"].numpy()
    assert (mask_all[ok] == MV["sam2"].numpy()[ok]).all()
    keep = np.where(ok)[0]
    if a.smoke:
        keep = np.sort(np.concatenate([keep[y_all[keep] == 0][:a.smoke // 2], keep[y_all[keep] == 1][:a.smoke - a.smoke // 2]]))
    out_dir = HERE / ("results_smoke" if a.smoke else "results")
    out_dir.mkdir(exist_ok=True)
    B = O.CFG["batch_images"]
    fn, W, model_dir = O.scorer(fam, M)
    W = W.cuda()
    rng = np.random.default_rng(O.CFG["bootstrap"]["seed"])
    res = {"family": fam, "model_dir": model_dir, "git_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
           capture_output=True, text=True).stdout.strip(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "conditions": RCFG["conditions"], "topk": O.CFG["topk"], "population": "kept SAM2 masks (gt.pt ok)",
           "mask_file": str((HERE / "mask_variants.pt").relative_to(REPO)), "structuring_element": MV["structuring_element"]}

    # (a) on all 395 + reference gate, identical to the spec-26 main (also consumes the same rng draw)
    t0 = time.time()
    clean = np.load(C.px_dir(O.DS) / "clean.npy", mmap_mode="r")
    sel395 = np.arange(len(y_all)) if not a.smoke else keep
    lo395, _ = O.run_cond(fn, W, clean[sel395], B)
    ref = json.loads((REPO / "experiments" / "derm7pt_failure_analysis" / fam / "output.json").read_text())["cells"]["clean"]["auc"]
    a395 = O.auroc(lo395, y_all[sel395])
    rng.integers(0, len(sel395), size=(O.CFG["bootstrap"]["n"], len(sel395)))      # spec-26 idx395 draw (keeps the stream aligned)
    res["check_a_395"] = {"n": int(len(sel395)), "auroc": a395, "reference_auroc": ref, "abs_diff": abs(a395 - ref),
                          "tolerance": O.CFG["gate_tolerance"]}
    print(f"[{fam}] (a) 395: AUROC {a395:.4f} vs reference {ref:.4f}", flush=True)
    if not a.smoke and abs(a395 - ref) > O.CFG["gate_tolerance"]:
        res["check_a_395"]["pass"] = False
        (out_dir / f"{fam}.json").write_text(json.dumps(res, indent=1))
        sys.exit(f"[{fam}] (a) gate failed; stopping")
    res["check_a_395"]["pass"] = True if not a.smoke else None

    y = y_all[keep]
    idx = rng.integers(0, len(keep), size=(O.CFG["bootstrap"]["n"], len(keep)))
    px = np.asarray(clean[keep])
    refc = O.run_cond(fn, W, px, B)
    res["clean"] = {"a_full": O.metrics(*refc, y, idx, None)}
    raw = {"ids_kept": [M["ids"][i] for i in keep], "a_full": {"logits": refc[0], "top": refc[1]}}
    # spec-26 reference (a) on the same 310 images
    s26 = REPO / RCFG["spec26_results"]
    if not a.smoke:
        r26 = json.loads((s26 / f"{fam}.json").read_text())["clean"]
        raw26 = torch.load(s26 / f"{fam}_raw.pt", weights_only=False)
        assert raw26["ids_kept"] == raw["ids_kept"]
        a26 = r26["a_full"]["auroc"]
        res["check_a_spec26"] = {"auroc_spec26": a26, "auroc_now": res["clean"]["a_full"]["auroc"],
                                 "abs_diff_auroc": abs(a26 - res["clean"]["a_full"]["auroc"]),
                                 "halfwidth_spec26": r26["a_full"]["auroc_halfwidth"], "halfwidth_now": res["clean"]["a_full"]["auroc_halfwidth"],
                                 "max_abs_logit_diff": float((raw26["clean"]["a_full"]["logits"] - refc[0]).abs().max()),
                                 "top3_identical_share": float((raw26["clean"]["a_full"]["top"] == refc[1]).all(1).float().mean())}
        res["spec26_sam2"] = {c: r26[c] for c in RCFG["conditions"]}
        print(f"[{fam}] (a) 310 vs derm7pt_lesion_occlusion: {res['check_a_spec26']}", flush=True)
    else:
        a26 = res["clean"]["a_full"]["auroc"]

    res["mask_variants"] = {}
    mk = mask_all[keep]
    for v in a.mask_variants:
        mv = MV[v].numpy()[keep]
        assert ((mv | mk) == mv).all()                       # every variant contains the SAM2 mask
        bb = [(np.ptp(np.where(m.any(1))[0]) + 1) * (np.ptp(np.where(m.any(0))[0]) + 1) / m.size for m in mv]
        d = {"mask_fraction_mean": float(mv.mean()), "bbox_fraction_mean": float(np.mean(bb)),
             "sam2_mask_fraction_mean": float(mk.mean()), "clean": {}}
        raw[v] = {}
        for cond in RCFG["conditions"]:
            lo, top = O.run_cond(fn, W, O.occlude(px, mv, cond), B)
            m = O.metrics(lo, top, y, idx, refc)
            m["retained_share_vs_spec26_a"] = (m["auroc"] - 0.5) / (a26 - 0.5)
            d["clean"][cond] = m
            raw[v][cond] = {"logits": lo, "top": top}
            print(f"[{fam}] {v} {cond}: AUROC {m['auroc']:.3f} ± {m['auroc_halfwidth']:.3f} ret {m['retained_share_vs_spec26_a']:.2f}", flush=True)
        res["mask_variants"][v] = d
    res["seconds_total"] = time.time() - t_start
    (out_dir / f"{fam}.json").write_text(json.dumps(res, indent=1))
    torch.save(raw, out_dir / f"{fam}_raw.pt")
    print(f"[{fam}] done in {res['seconds_total']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

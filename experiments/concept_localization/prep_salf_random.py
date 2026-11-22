#!/usr/bin/env python
"""RQ2 R2-7: SALF-CBM with its random-init concept layer as a model dir (added 2026-10-25).
GPU, project env.

W_c = experiments/cub_salfcbm/clip_vitb16/ckpt_sweep_seed0/W_c_step0.pt (CBL step 0 = nn.Linear init,
seed 0); head = the standard GLM-SAGA head (run.py::_fit_head, same cache and recipe as the sweep:
clip cutoff -1, crop targets, image batches). Gate: test top-1 within 0.005 of the sweep's step0.json.
Writes ckpt_sweep_seed0/step0_model/{W_c,W_g,b_g,proj_mean,proj_std}.pt + head_meta.json + concepts.txt,
read by run_maps_salfcbm.py --model-dir ... --out-family salfcbm_random. Diagnostic model only (D2).
--seed 2 (2026-10-25, matches the deployed seed): step-0 W_c regenerated as run.py draws it
(torch.manual_seed(seed) then nn.Linear(D, M, bias=False), = the deployed run's initial W_c; the draw is
checked against the saved seed-0 snapshot), head fit with the same seed, no sweep reference to gate
against -> clip_vitb16/random_init_seed2/, out-family salfcbm_random_seed2.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
SALF = REPO / "experiments" / "cub_salfcbm"
sys.path[:0] = [str(REPO / "src"), str(SALF)]
import run as R  # noqa: E402

if __name__ == "__main__":
    R.DATASET, R.CLIP_CUTOFF_OVERRIDE, R.TARGET_MODE, R.BATCH_MODE = "cub", -1.0, "crop", "image"
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    seed = ap.parse_args().seed
    sweep = SALF / "clip_vitb16" / "ckpt_sweep_seed0"
    W0 = torch.load(sweep / "W_c_step0.pt")
    torch.manual_seed(0)
    assert torch.equal(torch.nn.Linear(W0.shape[1], W0.shape[0], bias=False).weight.data, W0), "init draw not reproducible"
    if seed == 0:
        out, W_c = sweep / "step0_model", W0
    else:
        out = SALF / "clip_vitb16" / f"random_init_seed{seed}"
        torch.manual_seed(seed)
        W_c = torch.nn.Linear(W0.shape[1], W0.shape[0], bias=False).weight.data.clone()
    out.mkdir(exist_ok=True)
    res, arts = R._fit_head(Namespace(seed=seed, backbone="clip_vitb16"), R.cfg_load(), W_c)
    if seed == 0:
        ref = json.loads((sweep / "step0.json").read_text())["test_top1"]
        assert abs(res["test_top1"] - ref) < 0.005, (res["test_top1"], ref)
    torch.save(W_c, out / "W_c.pt")
    for k, v in arts.items():
        torch.save(v, out / f"{k}.pt")
    shutil.copy(SALF / "clip_vitb16" / "seed2_cc-1_bimage_interp-none" / "concepts.txt", out / "concepts.txt")
    res["note"] = f"R2-7 diagnostic: random-init concept layer (CBL step 0, seed {seed}) + standard head"
    (out / "head_meta.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))

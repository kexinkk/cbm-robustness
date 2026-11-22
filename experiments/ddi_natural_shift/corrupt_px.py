#!/usr/bin/env python
"""Project env: corrupted DDI pixels (2026-10-25, DDI + corruption follow-up to R3-4).

Same corruptor as the SkinCon / Derm7pt test cells (cbm.cfm.pixels.load_corrupted, skin branch):
the stored clean DDI pixels (<out>/px/ddi.npy = derm7pt.data.clean_image, SkinCon's preprocessing) go through
apply_hendrycks_imagenet / _apply_sensor with seed = hash((DDI_file, corruption, severity)) & 0xFFFFFFFF under
PYTHONHASHSEED=0. Output: <px_dir>/ddi_<corruption>_s<sev>.npy (uint8 NHWC, DDI_ID order) for severities 1-5.

    PYTHONHASHSEED=0 python corrupt_px.py --corruption fog --px-dir $TMPDIR/px
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from exp_common import PX  # noqa: E402

CHUNK = 32


def work(args):
    import torch
    torch.set_num_threads(1)
    from corruptions.corruption_eval import _apply_sensor
    from corruptions.hendrycks_imagenet import HENDRYCKS_IMAGENET_TRANSFORMS, apply_hendrycks_imagenet
    arr, ids, corruption, severity = args
    out = []
    for clean, i in zip(arr, ids):
        seed = hash((i, corruption, severity)) & 0xFFFFFFFF
        out.append(apply_hendrycks_imagenet(clean, corruption, severity, seed=seed)
                   if corruption in HENDRYCKS_IMAGENET_TRANSFORMS else _apply_sensor(clean, corruption, severity, seed))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", required=True)
    ap.add_argument("--px-dir", required=True)
    a = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0"
    out = Path(a.px_dir)
    out.mkdir(parents=True, exist_ok=True)
    clean = np.load(PX / "ddi.npy")
    ids = json.loads((PX / "ddi.json").read_text())["ids"]
    with mp.get_context("fork").Pool(max(1, (os.cpu_count() or 4) - 2)) as pool:
        for s in range(1, 6):
            jobs = [(clean[i:i + CHUNK], ids[i:i + CHUNK], a.corruption, s) for i in range(0, len(ids), CHUNK)]
            arr = np.concatenate(list(pool.imap(work, jobs)))
            assert arr.shape == clean.shape and arr.dtype == np.uint8, (arr.shape, arr.dtype)
            np.save(out / f"ddi_{a.corruption}_s{s}.npy", arr)
            print(f"[px] {a.corruption} s{s} {arr.shape}", flush=True)


if __name__ == "__main__":
    main()

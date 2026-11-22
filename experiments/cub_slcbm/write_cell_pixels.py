#!/usr/bin/env python
"""Pixel producer for SL-CBM's corrupted-cell evaluation (added 2026-10-04). Project env.

Writes the exact uint8 pixels every other family saw, so SL-CBM is evaluated on identical inputs:
  clean_<split>        CLIP-equivalent 224 of the original (== the cached clean z)
  test:<corr>:<sev>    the in-memory CUB corruptor (PYTHONHASHSEED=0, == every cached test cell)
  train:<corr>:<sev>   the seeded corrupted-train recipe (== cfm_features train_cells/openai_z)
-> <px>/<unit>.npy (uint8 NHWC) + <px>/<unit>.json {ids, classes}. Pixel generation runs in a pool.

    PYTHONHASHSEED=0 python write_cell_pixels.py --px $TMPDIR/px --unit test:fog:3
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from cbm.cfm import pixels  # noqa: E402
from cbm.dcbm.core import load_emb_split  # noqa: E402

CHUNK = 64


EMB_NAME = {"cub": "CUB", "skincon": "skincon", "derm7pt": "derm7pt"}


def listing(unit, ds="cub"):
    if unit.startswith("train:"):
        return pixels.train_fit_listing(ds, {"emb_name": EMB_NAME[ds]})
    split = unit.split("_", 1)[1] if unit.startswith("clean_") else "test"
    ids, _, y, classes = load_emb_split(ds, split)
    return list(ids), [classes[int(c)] for c in y]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--px", required=True)
    ap.add_argument("--unit", required=True)
    ap.add_argument("--dataset", default="cub", choices=("cub", "skincon", "derm7pt"))   # skin sets: 2026-10-07
    a = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0"
    px = Path(a.px)
    px.mkdir(parents=True, exist_ok=True)
    ids, cls = listing(a.unit, a.dataset)
    if a.unit.startswith("clean_"):
        kind, c, s = "clean", a.unit.split("_", 1)[1], None
    else:
        k, c, s = a.unit.split(":")
        kind, s = ("train_cell" if k == "train" else "cell"), int(s)
    jobs = [(a.dataset, kind, c, s, ids[i:i + CHUNK], cls[i:i + CHUNK]) for i in range(0, len(ids), CHUNK)]
    with mp.get_context("fork").Pool(max(1, (os.cpu_count() or 4) - 2)) as pool:
        arr = np.concatenate(list(pool.imap(pixels.work, jobs)))
    name = a.unit.replace(":", "_")
    np.save(px / f"{name}.npy", arr)
    (px / f"{name}.json").write_text(json.dumps({"ids": ids, "classes": cls}))
    print(f"[px] {a.unit} {arr.shape}", flush=True)


if __name__ == "__main__":
    main()

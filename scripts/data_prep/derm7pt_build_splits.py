#!/usr/bin/env python
"""Derm7pt official split → experiments/derm7pt_baseline/splits/{train,val,test}.tsv.

Reads meta/ from the data workspace (small CSVs, no image access), so it
runs on the login node. See datasets.derm7pt.data for the protocol.
"""
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from datasets.derm7pt.data import CRITERIA, build_manifests, read_manifest  # noqa: E402

if __name__ == "__main__":
    print(build_manifests())
    for s in ("train", "val", "test"):
        rows = read_manifest(s)
        print(s, dict(collections.Counter(r["label"] for r in rows)),
              dict(collections.Counter(r["diag5"] for r in rows)))
    print("criteria:", CRITERIA)

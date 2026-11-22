#!/usr/bin/env python
"""SkinCon Fitz17k → experiments/skincon_baseline/splits/{train,val,test}.tsv (+ concepts_ge50.txt).

CSV-only (no image access), runs on the login node. Protocol: datasets.skincon.data.
"""
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from datasets.skincon.data import build_manifests, read_manifest  # noqa: E402

if __name__ == "__main__":
    print(build_manifests())
    for s in ("train", "val", "test"):
        rows = read_manifest(s)
        print(s, dict(collections.Counter(r["label"] for r in rows)),
              dict(sorted(collections.Counter(r["fitzpatrick_scale"] for r in rows).items())))

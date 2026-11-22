#!/usr/bin/env python
"""Example selection + pixels for the RQ2 figures (added 2026-10-20, RQ2 plan F1/F2). Project env.

Pairs share their concept set, so an image where both members selected the same part-mapped concept
gives an exactly paired map without a new GPU pass:
  A = LF-CBM (LeGrad) vs SALF-CBM (native 7x7)     shared names = LF-CBM CUB list
  B = PCBM (LeGrad)   vs SL-CBM (native 14x14)     shared names = Koh's 112 attributes
Rule: both members correct on clean, same concept in both top-5, a keypoint of its part visible;
examples drawn with a fixed seed from these candidates.

Pixels (CLI): the figure images are re-generated with the cells' corruptor and hash seed and stored
in figures/example_px.npz (uint8, not committed).

    PYTHONHASHSEED=0 python examples.py --write-px
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from datasets.cub_parts import group_part_indices  # noqa: E402

PAIRS = {"A": ("lfcbm", "salfcbm"), "B": ("pcbm", "slcbm")}
FIG_CORRS = ["gaussian_noise", "patch_masking"]
FIG_SEVS = [1, 3, 5]
PX = HERE / "figures" / "example_px.npz"
PART_GROUP = {"beak": "head", "crown": "head", "forehead": "head", "left eye": "head",
              "right eye": "head", "nape": "head", "throat": "head",
              "left wing": "wing", "right wing": "wing", "tail": "tail",
              "left leg": "leg", "right leg": "leg",
              "back": "body", "belly": "body", "breast": "body"}


@lru_cache(None)
def labels(fam: str) -> dict:
    return json.loads((HERE / fam / "concept_parts.json").read_text())["concepts"]


@lru_cache(None)
def load(fam: str, cond: str) -> dict:
    return torch.load(HERE / fam / "maps" / f"{cond}.pt", map_location="cpu")


@lru_cache(None)
def gt() -> dict:
    return torch.load(HERE / "dcbm" / "maps" / "gt.pt", map_location="cpu")


def part_points(i: int, group: str) -> np.ndarray:
    """Visible keypoints [m,2] (x, y in the 224 crop) of a part group on image i."""
    g, idx = gt(), group_part_indices(group, PART_GROUP)
    return g["keypoints"][i][idx][g["visible"][i][idx]].numpy()


def candidates(pair: str) -> list[dict]:
    fa, fb = PAIRS[pair]
    A, B = load(fa, "clean"), load(fb, "clean")
    assert list(A["ids"]) == list(B["ids"]) == list(gt()["ids"])
    la, lb = labels(fa), labels(fb)
    out = []
    for i in range(len(A["ids"])):
        if A["pred"][i] != A["y"][i] or B["pred"][i] != B["y"][i]:
            continue
        slot_b = {lb[f"concept_{int(c)}"]["name"]: j for j, c in enumerate(B["concepts"][i])}
        for ja, c in enumerate(A["concepts"][i]):
            e = la[f"concept_{int(c)}"]
            if e["label"] in ("object", "none") or e["name"] not in slot_b or not len(part_points(i, e["label"])):
                continue
            out.append({"i": i, "id": A["ids"][i], "ja": ja, "jb": slot_b[e["name"]],
                        "name": e["name"], "group": e["label"]})
            break                                  # one concept per image
    return out


def pick(pair: str, n: int, seed: int = 0) -> list[dict]:
    c = candidates(pair)
    rng = np.random.default_rng(seed)
    return [c[j] for j in sorted(rng.choice(len(c), size=min(n, len(c)), replace=False))]


def conditions() -> list[str]:
    return ["clean"] + [f"{c}_s{s}" for c in FIG_CORRS for s in FIG_SEVS]


def write_px(n_per_pair: int) -> None:
    from corruptions.cub_corruption_eval import _build_cub_corrupt_fn, _cub_clean_image
    from cbm.dcbm.core import load_emb_split
    assert os.environ.get("PYTHONHASHSEED") == "0", "pin PYTHONHASHSEED=0 (corruption seeds = cells)"
    ids = sorted({e["id"] for p in PAIRS for e in pick(p, n_per_pair)})
    te_ids, _, y_all, classes = load_emb_split("cub", "test")
    row = {i: r for r, i in enumerate(te_ids)}
    cls_by_id = {i: classes[int(y_all[row[i]])] for i in ids}
    corrupt = _build_cub_corrupt_fn(cls_by_id)
    arrs = {}
    for cond in conditions():
        if cond == "clean":
            arrs[cond] = np.stack([_cub_clean_image(i, cls_by_id[i]) for i in ids])
        else:
            c, s = cond.rsplit("_s", 1)
            arrs[cond] = corrupt(ids, c, int(s))
    PX.parent.mkdir(exist_ok=True)
    np.savez_compressed(PX, ids=np.array(ids), **arrs)
    print(f"[px] {len(ids)} images x {len(arrs)} conditions -> {PX}")


def pixels() -> dict | None:
    if not PX.exists():
        return None
    z = np.load(PX)
    ids = list(z["ids"])
    return {"row": {i: r for r, i in enumerate(ids)}, **{k: z[k] for k in z.files if k != "ids"}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-px", action="store_true")
    ap.add_argument("--n-per-pair", type=int, default=12)
    a = ap.parse_args()
    if a.write_px:
        write_px(a.n_per_pair)

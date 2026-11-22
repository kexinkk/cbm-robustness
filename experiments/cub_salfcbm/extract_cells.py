#!/usr/bin/env python
"""SALF-CBM (CLIP ViT-B/16) forward on prepared pixels (added 2026-10-07). Project env.

Corrupted pixels come from experiments/cub_slcbm/write_cell_pixels.py, the shared producer every family's
cells were cut from (test:<corr>:<sev>, train:<corr>:<sev>); clean units use SALF's own 256/224 crop (see main). Per image it saves
  salf_c  [K]  softmax-pooled 7x7 concept maps (pre-standardization; what the head's scaler reads)
  logits  [C]  deployed head on (salf_c - proj_mean) / proj_std
Layout follows feature_family: DATA_DIR/salfcbm_feats/cub/{clean_<split>.pt, cells/<c>_s<s>.pt,
train_cells/<c>_sev<s>.pt} = {image_ids, classes, salf_c, logits}. Deployed model per config.yaml.

    python extract_cells.py --px $TMPDIR/px --unit test:fog:3
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
from datasets.paths import DATA_DIR  # noqa: E402
from cbm.salfcbm.model import spatial_pool  # noqa: E402

OUT = DATA_DIR / "salfcbm_feats" / "cub"
STAGE_P = bool(os.environ.get("STAGE_P"))   # local-family decomposition (2026-10-13): stage input only, own tree
if STAGE_P:
    OUT = DATA_DIR / "stage_p" / "salfcbm" / "cub"


def out_path(unit):
    if unit.startswith("clean_"):
        return OUT / f"{unit}.pt"
    k, c, s = unit.split(":")
    return OUT / ("train_cells" if k == "train" else "cells") / (f"{c}_sev{s}.pt" if k == "train" else f"{c}_s{s}.pt")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--px", required=True)
    ap.add_argument("--unit", required=True)
    a = ap.parse_args()
    dst = out_path(a.unit)
    if dst.exists():
        print(f"[skip] {dst}"); return
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    md = HERE / cfg["deployed"]["model_dir"]
    from run import Backbone   # SALF training script; module import only (main is guarded)
    bb = Backbone("clip_vitb16", cfg["concepts"]["grid"], "cuda", cfg["vit_cls"])
    W_c = torch.load(md / "W_c.pt").float().cuda()
    mu, sd = torch.load(md / "proj_mean.pt").float(), torch.load(md / "proj_std.pt").float()
    W_g, b_g = torch.load(md / "W_g.pt").float(), torch.load(md / "b_g.pt").float()
    if a.unit.startswith("clean_"):
        # Clean units use SALF's own training crop (Resize256 + CenterCrop224 = run.crops), which is
        # also the pre-crop of every corrupted CUB cell, so clean vs corrupted differ only by the
        # corruption. The shared producer's clean pixels are CLIP's 224 crop (the cached clean z),
        # on which this head scores 0.728 instead of 0.746 (gate failure, job 7510893_0, 2026-10-07).
        from run import crops, split_rows
        ids, _, y, classes = split_rows(a.unit.split("_", 1)[1])
        arr = np.concatenate([crops(ids[s:s + 256], y[s:s + 256], classes) for s in range(0, len(ids), 256)])
        meta = {"ids": list(ids), "classes": [classes[int(c)] for c in y]}
    else:
        name = a.unit.replace(":", "_")
        arr = np.load(Path(a.px) / f"{name}.npy", mmap_mode="r")
        meta = json.loads((Path(a.px) / f"{name}.json").read_text())
    g = cfg["concepts"]["grid"]
    cs, ps = [], []
    for i in range(0, len(arr), 64):
        f = bb(np.ascontiguousarray(arr[i:i + 64])).flatten(2).half().float()   # fp16 as in training prep
        if STAGE_P:   # p = grid mean of the feature map the concept layer convolves: [patch tokens ; CLS], 1536-d
            ps.append(f.mean(-1).cpu())
            continue
        maps = torch.einsum("bdp,md->bmp", f, W_c).reshape(len(f), -1, g, g)
        cs.append(spatial_pool(maps, cfg["pooling"]).cpu())
    if STAGE_P:
        dst.parent.mkdir(parents=True, exist_ok=True)
        P = torch.cat(ps)
        torch.save({"image_ids": meta["ids"], "classes": meta["classes"], "p": P,
                    "p_def": "grid mean of the 7x7 ViT-B/16 feature map [ln_post patch tokens ; CLS], 1536-d"}, dst)
        print(f"[unit] {a.unit} n={len(meta['ids'])} p={tuple(P.shape)}", flush=True)
        return
    c = torch.cat(cs)
    logits = ((c - mu) / sd) @ W_g.t() + b_g
    if a.unit == "clean_test":   # gate: deployed clean top-1 (head_meta) on the shared clean pixels
        classes = sorted(set(meta["classes"]))
        y = torch.tensor([classes.index(k) for k in meta["classes"]])
        acc = float((logits.argmax(1) == y).float().mean())
        ref = json.loads((md / "head_meta.json").read_text())["test_top1"]
        print(f"[gate] clean_test top-1 {acc:.4f} vs head_meta {ref:.4f}", flush=True)
        assert abs(acc - ref) < 0.01, "clean gate failed"
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"image_ids": meta["ids"], "classes": meta["classes"], "salf_c": c, "logits": logits}, dst)
    print(f"[unit] {a.unit} n={len(meta['ids'])} K={c.shape[1]}", flush=True)


if __name__ == "__main__":
    main()

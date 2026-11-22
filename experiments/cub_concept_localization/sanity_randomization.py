#!/usr/bin/env python
"""Model-randomization sanity check for the LeGrad port (Adebayo et al., NeurIPS'18)
(added 2026-10-03, RQ3 gate).

Re-computes clean maps for the first `--n` images with the attention/MLP weights of
the explained blocks (start_layer..end) re-initialised (seed 0), and compares them
with the saved trained-model maps of the same (image, concept). A faithful
attribution must change: pass if mean Spearman < `--max-spearman`.
Writes <family>/sanity_randomization.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from attribution import localization as L  # noqa: E402
from attribution.legrad_clip import LeGradCLIP, to_tensor  # noqa: E402
from corruptions.corruption_eval import _load_clip  # noqa: E402
from corruptions.cub_corruption_eval import _cub_clean_image  # noqa: E402
from cbm.families import Family  # noqa: E402
from run_maps import concept_directions  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-spearman", type=float, default=0.3)
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    dev = "cuda"
    F_ = Family("cub", args.family, device=dev)
    saved = torch.load(HERE / args.family / "maps" / "clean.pt")
    ids, sel = saved["ids"][: args.n], saved["concepts"][: args.n]
    _, _, _, classes = F_.core.load_emb_split("cub", "test")
    cls = {i: classes[int(c)] for i, c in zip(ids, saved["y"][: args.n])}
    model, _ = _load_clip(dev, "ViT-B/16")
    lg = LeGradCLIP(model, start_layer=cfg["attribution"]["start_layer"])
    torch.manual_seed(0)
    for blk in lg.vis.transformer.resblocks[lg.start:]:
        for p in blk.parameters():
            if p.dim() > 1:
                torch.nn.init.normal_(p, std=0.02)
    dirs = concept_directions(F_).to(dev)
    k = sel.shape[1]
    out = []
    for s in range(0, len(ids), 32):
        b = ids[s:s + 32]
        x = to_tensor(np.stack([_cub_clean_image(i, cls[i]) for i in b]), dev)
        m = lg.maps(x.repeat_interleave(k, 0), dirs[sel[s:s + 32].reshape(-1).to(dev)])
        out.append(m.reshape(len(b), k, -1).cpu())
    rand = torch.cat(out).reshape(-1, 196)
    trained = saved["maps"][: args.n].float().reshape(-1, 196)
    rho = L.spearman(trained, rand)
    res = {"n_images": len(ids), "n_maps": int(rho.numel()), "spearman_mean": float(rho.mean()),
           "spearman_median": float(rho.median()), "threshold": args.max_spearman,
           "pass": bool(rho.mean() < args.max_spearman), "randomized": f"blocks {lg.start}..end, N(0,0.02)"}
    (HERE / args.family / "sanity_randomization.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    main()

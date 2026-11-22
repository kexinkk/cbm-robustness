#!/usr/bin/env python
"""SALF-CBM native concept maps on CUB (added 2026-10-20, RQ2 plan E2). Project env.

SALF-CBM's concept map for concept k is its 7x7 map W_c[k] . f(x), f = CLIP ViT-B/16 [patch tokens ; CLS]
bilinearly resized to the 7x7 grid; the model softmax-pools exactly this map into c_k. Same population,
conditions and selection rule as run_maps.py (top-k concepts by clean contribution W_g[y,k] * standardized
c_k to the true-class logit of the deployed head). Maps are stored min-max normalized, [n,k,7,7].
Gate: pooled c of every condition vs the cached SALF cells (salfcbm_feats/cub), cos >= 0.9999.

    python run_maps_salfcbm.py --px $TMPDIR/px_cub      (pixels from write_pixels.py)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "cub_salfcbm"))
from cbm.families import Family  # noqa: E402
from datasets.paths import DATA_DIR  # noqa: E402
from cbm.salfcbm.model import spatial_pool  # noqa: E402
from concept_pool import select  # noqa: E402

CELLS = DATA_DIR / "salfcbm_feats" / "cub"


@torch.no_grad()
def _pass(bb, arr, art, y, sel, k, g, pool):
    W_c, W, b, mu, sd = art
    cs, preds, contribs, maps, acts = [], [], [], [], []
    for s in range(0, len(arr), 64):
        f = bb(np.ascontiguousarray(arr[s:s + 64])).flatten(2).half().float()     # fp16 as in training prep
        mp = torch.einsum("bdp,md->bmp", f, W_c)                                    # [b,K,49]
        c = spatial_pool(mp.reshape(len(f), -1, g, g), pool)
        a = (c - mu) / sd
        cs.append(c.cpu())
        preds.append((a @ W.t() + b).argmax(1).cpu())
        if sel is None:
            acts.append(a.cpu())
            continue
        idx = sel[s:s + 64].cuda()
        contribs.append((W[y[s:s + 64].cuda()].gather(1, idx) * a.gather(1, idx)).cpu())
        m = mp.gather(1, idx[:, :, None].expand(-1, -1, mp.shape[-1]))               # [b,k,49]
        mn, mx = m.min(-1, keepdim=True).values, m.max(-1, keepdim=True).values
        maps.append(((m - mn) / (mx - mn).clamp_min(1e-12)).reshape(len(idx), k, g, g).half().cpu())
    out = {"c": torch.cat(cs), "pred": torch.cat(preds)}
    if sel is None:
        out["acts"] = torch.cat(acts)
    else:
        out["contrib"], out["maps"] = torch.cat(contribs), torch.cat(maps)
    return out


def _gate(c, ids, cond):
    p = CELLS / ("clean_test.pt" if cond == "clean" else f"cells/{cond}.pt")
    d = torch.load(p, map_location="cpu", weights_only=False)
    row = {i: j for j, i in enumerate(d["image_ids"])}
    return float(F.cosine_similarity(c, d["salf_c"][[row[i] for i in ids]].float(), dim=1).min())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--px", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    scfg = yaml.safe_load((REPO / "experiments" / "cub_salfcbm" / "config.yaml").read_text())
    k, g, pool = cfg["concepts_per_image"], scfg["concepts"]["grid"], scfg["pooling"]
    px = Path(args.px)
    meta = json.loads((px / "meta.json").read_text())
    ids, y = meta["ids"], torch.tensor(meta["y"])
    md = Family("cub", "salfcbm").model_dir                    # deployed model (09_deployed_model_registry)
    art = tuple(torch.load(Path(md) / f"{n}.pt").float().reshape(*s).cuda() for n, s in
                [("W_c", (-1, 1536)), ("W_g", (-1, 370)), ("b_g", (-1,)), ("proj_mean", (1, -1)), ("proj_std", (1, -1))])
    from run import Backbone   # SALF training script; module import only (main is guarded)
    bb = Backbone("clip_vitb16", g, "cuda", scfg["vit_cls"])
    out_dir = HERE / "salfcbm" / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_src = HERE / "dcbm" / "maps" / "gt.pt"                # same population: ids checked below
    if not (out_dir / "gt.pt").exists():
        assert list(torch.load(gt_src)["ids"]) == list(ids)
        shutil.copy(gt_src, out_dir / "gt.pt")
    clean_p = out_dir / "clean.pt"
    if clean_p.exists():
        sel = torch.load(clean_p)["concepts"]
    else:
        a = _pass(bb, np.load(px / "clean.npy"), art, y, None, k, g, pool)["acts"].cuda()
        sel = select(art[1][y.cuda()] * a, "salfcbm", cfg)
    for cond in meta["conditions"]:
        out = out_dir / f"{cond}.pt"
        if out.exists():
            continue
        t0 = time.time()
        r = _pass(bb, np.load(px / f"{cond}.npy"), art, y, sel, k, g, pool)
        gate = _gate(r["c"], ids, cond)
        assert gate >= 0.9999, f"{cond}: salf_c gate failed {gate:.6f}"
        torch.save({"ids": ids, "y": y, "pred": r["pred"], "concepts": sel, "contrib": r["contrib"],
                    "maps": r["maps"], "gate_cos_min": gate, "model_dir": str(md)}, out)
        print(f"[cond] {cond} acc={float((r['pred'] == y).float().mean()):.4f} gate={gate:.6f} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""RQ2 R2-4 implementation check (added 2026-10-24): does our CLIP Surgery port (LeGradCLIP.surgery_tokens)
reproduce the paper's effect? GPU, project env.

CUB clean RQ2 population: per-patch cosine of CLIP ViT-B/16 patch tokens (ln_post @ proj) with the text
"a photo of a bird", vanilla vs Surgery tokens; map -> relu -> / max (as compute_metrics), soft IoU and
precision-IoU vs the bird mask, also for the inverted map; dataset prior map for reference.
Expected (Li et al., 2304.05653): vanilla is "opposite" (inverted map overlaps more), Surgery is not.
Output cub/surgery_sanity.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE)]
import exp_common as C  # noqa: E402
from compute_metrics import pos_norm, soft_overlap  # noqa: E402
from attribution import localization as L  # noqa: E402
from attribution.legrad_clip import LeGradCLIP, to_tensor  # noqa: E402
from corruptions.corruption_eval import _load_clip  # noqa: E402


@torch.no_grad()
def main() -> None:
    import clip
    model, _ = _load_clip("cuda", "ViT-B/16")
    text = F.normalize(model.encode_text(clip.tokenize(["a photo of a bird"]).cuda()).float(), dim=-1)[0]
    lg = LeGradCLIP(model)
    arr, gt = C.pixels("cub", "clean"), torch.load(HERE / "cub" / "gt.pt")
    ok = gt["obj_mask"].flatten(1).any(1)
    maps = {"vanilla": [], "surgery": []}
    for s in range(0, len(arr), 50):
        x = to_tensor(arr[s:s + 50].copy(), "cuda")
        for nm, t in (("vanilla", lg.tokens(x)), ("surgery", lg.surgery_tokens(x))):
            sim = F.normalize(t[:, 1:] @ lg.vis.proj, dim=-1) @ text
            maps[nm].append(sim.reshape(len(x), 14, 14).cpu())
    mask = gt["obj_mask"][ok]
    res = {"prior": soft_overlap(pos_norm(gt["prior"].expand(int(ok.sum()), 224, 224).clone()), mask)}
    for nm, ms in maps.items():
        m = torch.cat(ms)[ok]
        res[nm] = soft_overlap(pos_norm(L.upsample(m)), mask)
        res[nm + "_inverted"] = soft_overlap(pos_norm(L.upsample(-m)), mask)
    (HERE / "cub" / "surgery_sanity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""RQ2 R2-6: locality of SALF-CBM's training target (added 2026-10-25). GPU, project env.

Is SALF-CBM's below-prior native map already in its target? Per CUB RQ2 image (clean), the paper's
visual-prompting target P [370, 7x7] exactly as trained (salfcbm/targets.py::local_targets, crop mode,
grid 7, radius 32, OpenAI CLIP ViT-B/16, the deployed model's 370 concept names, no prompt template).
Two map sets on the deployed model's clean top-5 by contribution (cub/salfcbm/maps/clean.pt):
  salfcbm_target      (P - mu_k)^3, mu_k = concept mean over all images x cells: the form the CBL
                      objective (LF-CBM cos_similarity_cubed_single) fits
  salfcbm_target_raw  P (raw cosine)
Class map = head over the centred targets of all 370 concepts, sum_k (w_k / sigma_k)(P_k - mu_k).
pred / prob_y / contrib copied from the native run; prob_y_masked NaN (AD not defined for a target).
Diagnostics (salfcbm_target/diagnostics.json): share of target variance within images (across the 49
cells) vs between images, over all concepts and for the top-5 slots.
Then compute_metrics.py --family salfcbm_target(_raw); clean only.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(HERE)]
import exp_common as C  # noqa: E402
from cbm.salfcbm.targets import local_targets  # noqa: E402

B, G = 20, 7


def within_share(P: torch.Tensor) -> float:
    """P [n,K,cells]: mean over concepts of (mean within-image variance) / (total variance)."""
    tot = P.permute(1, 0, 2).reshape(P.shape[1], -1).var(1)
    win = P.var(2).mean(0)
    return float((win / tot.clamp_min(1e-12)).mean())


@torch.no_grad()
def main() -> None:
    import clip
    ds = "cub"
    M = C.meta(ds)
    md = Path(M["model_dir"]["salfcbm"])
    names = [c for c in (md / "concepts.txt").read_text().split("\n") if c.strip()]
    cm, _ = clip.load("ViT-B/16", device="cuda", jit=False)
    cm.eval()
    T = torch.cat([cm.encode_text(clip.tokenize(names[s:s + 256]).cuda()).float() for s in range(0, len(names), 256)])
    T = T / T.norm(dim=-1, keepdim=True)
    arr = C.pixels(ds, "clean")
    P = torch.cat([local_targets(cm, arr[s:s + B].copy(), T, grid=G, radius=32) for s in range(0, len(arr), B)]).float()
    print(f"[target] P {tuple(P.shape)}", flush=True)
    nat = torch.load(HERE / ds / "salfcbm" / "maps" / "clean.pt")
    sel, y = nat["concepts"], nat["y"]
    W = torch.load(md / "W_g.pt").float()
    sd = torch.load(md / "proj_std.pt").float().reshape(-1)
    Pc = P - P.mean((0, 2), keepdim=True)
    cmap = torch.einsum("bkp,bk->bp", Pc, C.class_weights(W, y) / sd).reshape(len(P), G, G)
    n = len(P)
    for fam, Q in (("salfcbm_target", Pc ** 3), ("salfcbm_target_raw", P)):
        sub = Q.gather(1, sel[:, :, None].expand(-1, -1, Q.shape[-1])).reshape(n, -1, G, G)
        r = {"pred": nat["pred"], "prob_y": nat["prob_y"], "prob_y_masked": torch.full((n,), math.nan),
             "contrib": nat["contrib"], "maps": C.maxabs(sub), "maps_act": C.maxabs(sub), "class_map": C.maxabs(cmap)}
        C.save_v2(C.out_dir(ds, fam) / "clean.pt", r, nat["ids"], y, sel, sel, None, f"{md} (training target)")
    top5 = P.gather(1, sel[:, :, None].expand(-1, -1, P.shape[-1]))
    diag = {"within_image_share_all_concepts": within_share(P),
            "within_image_share_top5_slots": within_share(top5),
            "spatial_std_mean_top5": float(top5.std(2).mean()), "between_image_std_mean_top5": float(top5.mean(2).std(0).mean()),
            "cosine_range_top5": [float(top5.min()), float(top5.max())]}
    (HERE / ds / "salfcbm_target" / "diagnostics.json").write_text(json.dumps(diag, indent=1))
    print(json.dumps(diag, indent=1))


if __name__ == "__main__":
    main()

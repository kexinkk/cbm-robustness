#!/usr/bin/env python
"""RQ2 R2-3: cascading model-randomization sanity check (Adebayo et al., NeurIPS'18; added 2026-10-24,
10_rq2_plan.md §10). GPU; project env (dcbm / lfcbm / pcbm / salfcbm), third_party/sl-cbm env (slcbm), third_party/CFM env (cfm).

CUB clean, 100 images (fixed-seed draw from the RQ2 population). Cascade from the top, each step keeps the
previous ones: head -> concept layer -> last ViT block -> last two ViT blocks. A randomized parameter
tensor is redrawn from a Gaussian with its own mean and std (scale kept). Per step, against the original
model: Spearman and top-20 % IoU of the class map and of the top-1 concept map (the image's clean top-1
by contribution), plus accuracy. Map sources as in the main runs (LeGrad for global families, native
maps for local ones). A map that does not decorrelate when its model is randomized is not explaining
that model.
Concept layer = centroids (DCBM), W_c (LF-CBM, SALF-CBM), CAVs (PCBM), token_projection (SL-CBM), SAE (CFM).
Output <ds>/randomization/<family>.json.

    python run_randomization.py --family lfcbm
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(HERE)]
import exp_common as C  # noqa: E402

STEPS = ("original", "head", "concept_layer", "block_-1", "block_-2")
N_IMG, SEED, BS = 100, 0, 25


def reinit_(params, gen: torch.Generator) -> None:
    for p in params:
        if p.numel() > 1:
            p.data.copy_(torch.randn(p.shape, generator=gen).to(p) * p.data.float().std() + p.data.float().mean())


def rank_corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ra, rb = a.argsort(1).argsort(1).float(), b.argsort(1).argsort(1).float()
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1)).clamp_min(1e-12)


def top_iou(a: torch.Tensor, b: torch.Tensor, q: float = 0.2) -> torch.Tensor:
    k = max(1, int(q * a.shape[1]))
    ta, tb = a >= a.topk(k, 1).values[:, -1:], b >= b.topk(k, 1).values[:, -1:]
    return (ta & tb).sum(1).float() / (ta | tb).sum(1).float()


def setup(fam: str, ds: str):
    """-> (maps_fn(xb, yb, k0b) -> (class_map, concept_map, pred), {step: params to redraw})."""
    if fam in ("dcbm", "lfcbm", "pcbm"):
        from attribution.legrad_clip import LeGradCLIP, to_tensor
        from corruptions.corruption_eval import _load_clip
        from cbm.families import Family
        from run_maps_legrad import class_direction, concept_directions
        F_ = Family(ds, fam, device="cuda")
        lg = LeGradCLIP(_load_clip("cuda", "ViT-B/16")[0], start_layer=C.CFG["attribution"]["start_layer"])
        key = {"dcbm": "centroids", "lfcbm": "W_c", "pcbm": "cavs"}[fam]

        def maps(xb, yb, k0):
            x = to_tensor(xb, "cuda")
            z = lg.encode(x)
            if fam == "dcbm":
                F_.art["norms_sq"] = (F_.art["centroids"] ** 2).sum(1)
            lo = F_.core.logits_from_std(F_.core.std_acts_from_emb(z, F_.art), F_.art)
            return lg.maps(x, class_direction(F_, z, yb)), lg.maps(x, concept_directions(F_).cuda()[k0]), lo.argmax(1)
        blocks = lg.vis.transformer.resblocks
        return maps, {"head": [F_.art["W_g"]], "concept_layer": [F_.art[key]],
                      "block_-1": list(blocks[-1].parameters()), "block_-2": list(blocks[-2].parameters())}
    if fam == "salfcbm":
        import yaml
        sys.path.insert(0, str(REPO / "experiments" / "cub_salfcbm"))
        from run import Backbone
        from run_maps_salfcbm import forward
        md = Path(C.meta(ds)["model_dir"]["salfcbm"])
        scfg = yaml.safe_load((REPO / "experiments" / "cub_salfcbm" / "config.yaml").read_text())
        g, pool = scfg["concepts"]["grid"], scfg["pooling"]
        W = torch.load(md / "W_g.pt").float().cuda()
        art = [torch.load(md / "W_c.pt").float().reshape(W.shape[1], -1).cuda(), W,
               torch.load(md / "b_g.pt").float().reshape(-1).cuda(),
               torch.load(md / "proj_mean.pt").float().reshape(1, -1).cuda(),
               torch.load(md / "proj_std.pt").float().reshape(1, -1).cuda()]
        bb = Backbone("clip_vitb16", g, "cuda", scfg["vit_cls"])

        def maps(xb, yb, k0):
            mp, _, _, lo = forward(bb, xb, tuple(art), g, pool)
            cm = torch.einsum("bkp,bk->bp", mp, C.class_weights(art[1], yb) / art[4].reshape(-1))
            return cm.reshape(len(xb), g, g), mp[torch.arange(len(xb)), k0].reshape(len(xb), g, g), lo.argmax(1)
        blocks = bb.lg.vis.transformer.resblocks
        return maps, {"head": [art[1]], "concept_layer": [art[0]],
                      "block_-1": list(blocks[-1].parameters()), "block_-2": list(blocks[-2].parameters())}
    if fam == "slcbm":
        import os
        import yaml
        import run_maps_slcbm as RS
        XF = RS.XF
        XF.set_dataset(ds, RS.CONCEPT_SET[ds])
        md = Path(C.meta(ds)["model_dir"]["slcbm"])
        deployed = yaml.safe_load((XF.EXP / "config.yaml").read_text())["deployed_seed"]
        os.environ.setdefault("DCBM_CUB_DIR", "/nonexistent")
        art = [torch.load(md / f"{n}.pt").float().cuda() for n in ("W_g", "b_g", "proj_mean", "proj_std")]
        m = RS.XF.load_model(deployed, "_paper")
        os.chdir(REPO)
        gamma = m.classifier[0].weight.float()

        def maps(xb, yb, k0):
            _, tok, _, lo = RS.forward(m, xb, tuple(art))
            v = gamma * C.class_weights(art[0], yb) / art[3].reshape(-1)
            cm = torch.einsum("bpk,bk->bp", tok, v - v.mean(1, keepdim=True))
            return cm.reshape(len(xb), 14, 14), tok[torch.arange(len(xb)), :, k0].reshape(len(xb), 14, 14), lo.argmax(1)
        blocks = m.backbone.visual.transformer.resblocks
        return maps, {"head": [art[0]], "concept_layer": list(m.token_projection.parameters()),
                      "block_-1": list(blocks[-1].parameters()), "block_-2": list(blocks[-2].parameters())}
    if fam == "cfm":
        from cbm.cfm.plan import load_cfg
        from run_maps_cfm import CFMDense, acts_logits
        md = Path(C.meta(ds)["model_dir"]["cfm"])
        art = [torch.load(md / f"{n}.pt").float().cuda() for n in ("W_g", "b_g", "proj_mean", "proj_std")]
        m = CFMDense(load_cfg(REPO / "experiments" / "cfm_features" / "config.yaml")["cfm"], "cuda")

        def maps(xb, yb, k0):
            d, _, lo = acts_logits(m, xb, tuple(art))
            cm = torch.einsum("bpk,bk->bp", d, C.class_weights(art[0], yb) / art[3].reshape(-1))
            return cm.reshape(len(xb), 14, 14), d[torch.arange(len(xb)), :, k0].reshape(len(xb), 14, 14), lo.argmax(1)
        blocks = m.visual.transformer.resblocks
        return maps, {"head": [art[0]], "concept_layer": list(m.model.autoencoder.parameters()),
                      "block_-1": list(blocks[-1].parameters()), "block_-2": list(blocks[-2].parameters())}
    raise ValueError(fam)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=("dcbm", "lfcbm", "pcbm", "salfcbm", "slcbm", "cfm"))
    ap.add_argument("--dataset", default="cub")
    a = ap.parse_args()
    ds, fam = a.dataset, a.family
    M = C.meta(ds)
    idx = np.sort(np.random.default_rng(SEED).permutation(len(M["ids"]))[:N_IMG])
    arr = np.asarray(C.pixels(ds, "clean"))[idx]
    y = torch.tensor(M["y"][fam])[idx].cuda()
    k0 = torch.load(HERE / ds / fam / "maps" / "clean.pt")["concepts"][idx, 0].cuda()
    maps_fn, params = setup(fam, ds)
    gen = torch.Generator().manual_seed(SEED)

    def run():
        cs, ks, ps = [], [], []
        for s in range(0, N_IMG, BS):
            cm, km, p = maps_fn(arr[s:s + BS].copy(), y[s:s + BS], k0[s:s + BS])
            cs.append(cm.float().flatten(1).cpu()); ks.append(km.float().flatten(1).cpu()); ps.append(p.cpu())
        return torch.cat(cs), torch.cat(ks), torch.cat(ps)

    ref_c, ref_k, pred = run()
    res = {"n_images": N_IMG, "seed": SEED, "steps": {}}
    for step in STEPS:
        if step != "original":
            reinit_(params[step], gen)
            c_, k_, pred = run()
        else:
            c_, k_ = ref_c, ref_k
        res["steps"][step] = {"acc": float((pred == y.cpu()).float().mean()),
                              "class_rho": float(rank_corr(ref_c, c_).mean()), "class_top20_iou": float(top_iou(ref_c, c_).mean()),
                              "concept_rho": float(rank_corr(ref_k, k_).mean()), "concept_top20_iou": float(top_iou(ref_k, k_).mean())}
        print(step, json.dumps(res["steps"][step]), flush=True)
    out = HERE / ds / "randomization"
    out.mkdir(exist_ok=True)
    (out / f"{fam}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

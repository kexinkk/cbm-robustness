#!/usr/bin/env python
"""SALF-CBM native 7x7 maps, RQ3 (added 2026-10-20). Project env, GPU.

Same forward as cub_concept_localization/run_maps_salfcbm.py (CLIP ViT-B/16 [patch ; CLS] resized to
7x7, 1x1 concept layer W_c, softmax pooling). Concept map = W_c[k] . f per cell; class map = the head
applied per cell, sum_k (w_k / sigma_k) map_k (w = true-class row, margin row on binary heads).
AI / AD / AG: true-class probability on image and on image x min-max class map. Gate: pooled c vs the
cached SALF cells (salfcbm_feats/<ds>; clean_test there is the 256/224 crop = our clean frame).

    python run_maps_salfcbm.py --dataset skincon
Added 2026-10-24 (RQ2 10_rq2_plan.md §10), defaults = the deployed run above:
  R2-2 backbone control: --backbone {resnet18_cub, vit_b16_in} --model-dir <SALF run> --out-family <name>;
       own clean top-5, no cell gate (no cached cells for these models), clean accuracy logged instead.
  R2-4 CLIP Surgery: --surgery -> maps / class map from v-v-attention patch tokens (LeGradCLIP.surgery_tokens),
       prediction, AD input and gate from the unchanged forward; concepts = the native run's.
    python run_maps_salfcbm.py --dataset cub --backbone resnet18_cub --out-family salfcbm_rn18 \
        --model-dir experiments/cub_salfcbm/resnet18_cub/seed0_cc-1_bimage_interp-none
    python run_maps_salfcbm.py --dataset cub --surgery --out-family salfcbm_surgery
Added 2026-10-27: --backbone resnet50_released -> the authors' released ImageNet
  checkpoint (~/show-and-tell/salf-cbm_models/imagenet, HF microsoft/resnet-50 trunk as their cbm.py), at the
  12x12 softmax setting the equivalence check identified (experiments/imagenet_salfcbm_equivalence); clean only.
    python run_maps_salfcbm.py --dataset imagenet --backbone resnet50_released --out-family salfcbm_released \
        --model-dir ~/show-and-tell/salf-cbm_models/imagenet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "cub_salfcbm")]
import exp_common as C  # noqa: E402
from datasets.paths import DATA_DIR  # noqa: E402
from cbm.salfcbm.model import spatial_pool  # noqa: E402

B = 64
RELEASED = Path.home() / "show-and-tell"
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@torch.no_grad()
def forward(bb, arr, art, g, pool):
    W_c, W, b, mu, sd = art
    f = bb(np.ascontiguousarray(arr)).flatten(2)
    if getattr(bb, "fp16_cache", True):
        f = f.half().float()                                               # fp16 as in training prep
    mp = torch.einsum("bdp,md->bmp", f, W_c)                               # [b,K,g*g]
    c = spatial_pool(mp.reshape(len(f), -1, g, g), pool)
    a = (c - mu) / sd
    return mp, c, a, a @ W.t() + b


class ReleasedRN50:
    """The released SALF-CBM ImageNet backbone: HF microsoft/resnet-50 without the pooler (their cbm.py),
    last_hidden_state [B,2048,7,7] resized to the grid. fp32 throughout, as the released inference code."""
    fp16_cache = False

    def __init__(self, grid: int, device: str):
        sys.path.insert(0, str(RELEASED))
        import data_utils as released_data_utils
        m, _ = released_data_utils.get_target_model("resnet50_imagenet", device)
        self.net = torch.nn.Sequential(*list(m.resnet.children())[:-1]).eval()
        self.grid, self.dev = grid, device

    @torch.no_grad()
    def __call__(self, imgs: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().div(255).to(self.dev)
        x = (x - torch.tensor(IMNET_MEAN, device=self.dev).view(1, 3, 1, 1)) / torch.tensor(IMNET_STD, device=self.dev).view(1, 3, 1, 1)
        f = self.net(x).last_hidden_state
        return torch.nn.functional.interpolate(f, size=(self.grid, self.grid), mode="bilinear", align_corners=False)


class SurgeryBackbone:
    """CLIP ViT-B/16 features as Backbone("clip_vitb16"), patch tokens from CLIP Surgery's v-v path."""

    def __init__(self, bb):
        assert bb.name == "clip_vitb16"
        self.bb = bb

    @torch.no_grad()
    def __call__(self, imgs: np.ndarray) -> torch.Tensor:
        from attribution.legrad_clip import to_tensor
        t = self.bb.lg.surgery_tokens(to_tensor(imgs, self.bb.dev))                  # [B,197,768]
        p = t[:, 1:].transpose(1, 2).reshape(len(t), t.shape[-1], 14, 14)
        f = torch.cat([p, t[:, :1].transpose(1, 2).unsqueeze(-1).expand(-1, -1, 14, 14)], 1) if self.bb.vit_cls else p
        return torch.nn.functional.interpolate(f, size=(self.bb.grid, self.bb.grid), mode="bilinear", align_corners=False)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--backbone", default="clip_vitb16", choices=("clip_vitb16", "resnet18_cub", "vit_b16_in", "resnet50_released"))
    ap.add_argument("--model-dir", default=None, help="default: the deployed model of the registry")
    ap.add_argument("--out-family", default="salfcbm")
    ap.add_argument("--surgery", action="store_true")
    ap.add_argument("--shown", action="store_true", help="per condition: top-k by contribution to the PREDICTED class (what the user sees), class map of the predicted class; output <family>_shown")
    ap.add_argument("--conds", default=None, help="comma-separated subset of conditions (default: all)")
    ap.add_argument("--concept-source", default=None, choices=("clean", "corrupted"), help="E11: default = config concept_source; corrupted = per-condition top-5 by contribution to the predicted class (= --shown selection) -> <family>/maps_corrupted/")
    a_ = ap.parse_args()
    corrupted = C.concept_source(a_.concept_source) == "corrupted"
    a_.shown = a_.shown or corrupted
    if a_.shown:
        assert a_.out_family == "salfcbm" and not a_.surgery and a_.model_dir is None
        a_.out_family = "salfcbm_shown"
    ds = a_.dataset
    M = C.meta(ds)
    ids, y = M["ids"], torch.tensor(M["y"]["salfcbm"])
    md = Path(M["model_dir"]["salfcbm"]) if a_.model_dir is None else (REPO / Path(a_.model_dir).expanduser()).resolve()
    control = a_.model_dir is not None
    assert not (control and a_.surgery) and (a_.out_family != "salfcbm") == (control or a_.surgery or a_.shown)
    scfg = yaml.safe_load((REPO / "experiments" / "cub_salfcbm" / "config.yaml").read_text())
    g, pool = scfg["concepts"]["grid"], scfg["pooling"]          # same architecture on every dataset
    released = a_.backbone == "resnet50_released"
    if released:
        g, pool = 12, "softmax"                                  # imagenet_salfcbm_equivalence: exact match
    W_g = torch.load(md / "W_g.pt").float()
    art = (torch.load(md / "W_c.pt").float().reshape(W_g.shape[1], -1).cuda(), W_g.cuda(),
           torch.load(md / "b_g.pt").float().reshape(-1).cuda(),
           torch.load(md / "proj_mean.pt").float().reshape(1, -1).cuda(),
           torch.load(md / "proj_std.pt").float().reshape(1, -1).cuda())
    W, sd = art[1], art[4].reshape(-1)
    from run import Backbone   # SALF training script; module import only
    bb = ReleasedRN50(g, "cuda") if released else Backbone(a_.backbone, g, "cuda", scfg["vit_cls"])
    bb_maps = SurgeryBackbone(bb) if a_.surgery else bb
    cells = DATA_DIR / "salfcbm_feats" / ds
    out = C.out_dir(ds, "salfcbm", "maps_corrupted") if corrupted else C.out_dir(ds, a_.out_family)
    clean_p = out / "clean.pt"
    if a_.shown:
        sel_con = sel_act = None
    elif a_.surgery:
        d0 = torch.load(C.out_dir(ds, "salfcbm") / "clean.pt")
        sel_con, sel_act = d0["concepts"], d0["concepts_act"]
    elif clean_p.exists():
        d0 = torch.load(clean_p)
        sel_con, sel_act = d0["concepts"], d0["concepts_act"]
    else:
        arr = C.pixels(ds, "clean")
        a0 = torch.cat([forward(bb, arr[s:s + B], art, g, pool)[2] for s in range(0, len(ids), B)])
        sel_con, sel_act = C.select_v2(W, y.cuda(), a0)
    for cond in (["clean"] if released else (a_.conds.split(",") if a_.conds else M["conditions"])):
        dst = out / f"{cond}.pt"
        if dst.exists():
            continue
        arr = C.pixels(ds, cond)
        r = {k: [] for k in ("pred", "prob_y", "prob_y_masked", "contrib", "maps", "maps_act", "class_map", "c")}
        sc, sa = [], []
        for s in range(0, len(ids), B):
            xb, yb = arr[s:s + B].copy(), y[s:s + B].cuda()
            mp, c, av, lo = forward(bb, xb, art, g, pool)
            if a_.surgery:
                mp = forward(bb_maps, xb, art, g, pool)[0]
            pr = lo.argmax(1)
            wrow = C.class_weights(W, pr if a_.shown else yb)
            if a_.shown:
                ic, ia = C.topk(wrow * av).cuda(), C.topk(av).cuda()
                sc.append(ic.cpu()); sa.append(ia.cpu())
            else:
                ic, ia = sel_con[s:s + B].cuda(), sel_act[s:s + B].cuda()
            r["pred"].append(pr.cpu()); r["prob_y"].append(C.prob_of(lo, yb)); r["c"].append(c.cpu())
            r["contrib"].append((wrow.gather(1, ic) * av.gather(1, ic)).cpu())
            for key, idx in (("maps", ic), ("maps_act", ia)):
                sub = mp.gather(1, idx[:, :, None].expand(-1, -1, mp.shape[-1]))
                r[key].append(C.maxabs(sub.reshape(len(xb), -1, g, g)))
            cm = torch.einsum("bkp,bk->bp", mp, wrow / sd).reshape(len(xb), g, g)
            r["class_map"].append(C.maxabs(cm))
            r["prob_y_masked"].append(C.prob_of(forward(bb, C.masked_uint8(xb, cm), art, g, pool)[3], yb))
        c_all = torch.cat(r.pop("c"))
        if control or C.gate_off(ds):                    # E12 PartImageNet: no cached cells, own clean forward
            C.save_v2(dst, r, ids, y, sel_con, sel_act, None, str(md))
            continue
        ref = torch.load(cells / ("clean_test.pt" if cond == "clean" else f"cells/{cond}.pt"),
                         map_location="cpu", weights_only=False)
        row = {i: j for j, i in enumerate(ref["image_ids"])}
        gate = C.cos_min(c_all, ref["salf_c"][[row[i] for i in ids]])
        assert gate >= C.CFG["gate_min_cos"], f"{cond}: salf_c gate failed {gate:.6f}"
        C.save_v2(dst, r, ids, y, torch.cat(sc) if a_.shown else sel_con, torch.cat(sa) if a_.shown else sel_act, gate, str(md))


if __name__ == "__main__":
    main()

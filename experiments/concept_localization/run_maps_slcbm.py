#!/usr/bin/env python
"""SL-CBM native concept saliency maps, RQ3 (added 2026-10-20). Runs in the sl-cbm env, GPU.

Concept map = token_concepts[:, :, k] (14x14), the authors' own `attribute()` map. Class map = the head
applied per token: the head reads (LayerNorm(c) - mu) / sigma, so the per-concept weight is
v_k = gamma_k w_k / sigma_k centred over concepts (LayerNorm's mean subtraction; its 1/std is a positive
per-image scale), w = true-class row (margin row on binary heads). AI / AD / AG: true-class probability
on image and on image x min-max class map. Deployed model per the registry: CUB 112 attributes,
SkinCon all 48 (skincon_slcbm_allconcepts), Derm7pt PCBM's 8 (derm7pt_slcbm). Gate: CLIP CLS z of the
same forward vs the cached OpenAI z (clean only where the frame matches the cached clean z).

    python run_maps_slcbm.py --dataset skincon
Added 2026-10-24 (RQ2 10_rq2_plan.md §10), defaults = the deployed run above:
  R2-2 backbone control (CUB): --backbone rn18 -> the paper-backbone gate model (resnet18_cub, released
       RN18 CAV bank, experiments/cub_slcbm/rn18_seed{0,1,2}); seed = best clean accuracy on the RQ2
       population; head = the model's own LayerNorm + linear (no folded standardizer); no z gate.
  R2-4 CLIP Surgery: --surgery -> maps / class map from v-v-attention patch tokens (LeGradCLIP.surgery_tokens),
       prediction, AD input and gate from the unchanged forward; concepts = the native run's.
    python run_maps_slcbm.py --dataset cub --backbone rn18
    python run_maps_slcbm.py --dataset cub --surgery
Added 2026-10-27: --backbone rn18_released -> the authors' released CUB checkpoint
  (Drive data_ckpt.zip, ckpt/CUB/spss_resnet_cbm_TCAV_1.0_1.0_1.0; same arch + CAV bank as rn18), clean only
  -> cub/slcbm_released. No model of ours in the loop.
    python run_maps_slcbm.py --dataset cub --backbone rn18_released
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "cub_slcbm")]
import exp_common as C  # noqa: E402
import extract_features as XF  # noqa: E402

RELEASED_RN18 = XF.DATA / "checkpoints" / "slcbm" / "data" / "ckpt" / "CUB" / "spss_resnet_cbm_TCAV_1.0_1.0_1.0"
CONCEPT_SET = {"cub": "paired", "skincon": "all", "derm7pt": "paired"}     # = 09_deployed_model_registry
B = 64


@torch.no_grad()
def forward(m, arr, art, lg=None):
    """lg: LeGradCLIP on m.backbone -> token concepts from CLIP Surgery's v-v path (R2-4)."""
    W, b, mu, sd = art
    x = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float().div(255).cuda()
    z, _ = m.backbone.encode_image(m.normalizer(x))
    c, tok = m.encode_as_concepts(x, return_token_concepts=True)              # tok [b,196,K] (RN18 [b,7,7,K])
    if lg is not None:
        tok = m.token_projection(lg.surgery_tokens(m.normalizer(x))[:, 1:])
        if m.concept_softmax:
            tok = tok.softmax(2)
    a = (m.classifier[0](c) - mu) / sd
    return z, tok.float().reshape(len(x), -1, tok.shape[-1]), a, a @ W.t() + b


def load_rn18(seed: int | None):
    """SL-CBM paper-backbone model (train_slcbm.py --backbone rn18), as XF.load_model for ViT-B/16.
    seed None = the authors' released weights (RELEASED_RN18)."""
    os.chdir(XF.SLCBM)
    sys.path.insert(0, str(XF.SLCBM))
    import importlib
    constants = importlib.import_module("utils.constants")
    constants.dataset_constants.CUB_DATA_DIR = os.environ["DCBM_CUB_DIR"]
    constants.dataset_constants.CUB_PROCESSED_DIR = str(XF.DATA / "checkpoints" / "slcbm" / "cub_processed")
    from models.spss_cbm import spss_pcbm
    from utils.common_utils import load_backbone, load_concept_bank, backbone_configure, concept_bank_configure
    bank = load_concept_bank(concept_bank_configure(
        concept_bank=str(XF.DATA / "checkpoints" / "slcbm" / "concept_banks" / "cub_resnet18_cub_0.1_100.pkl"), device="cuda"))
    bb = load_backbone(backbone_configure(backbone_name="resnet18_cub", backbone_ckpt=str(Path.home() / ".torch" / "models"),
                                          device="cuda"))
    wdir = RELEASED_RN18 if seed is None else XF.EXP / f"rn18_seed{seed}"
    sd = torch.load(wdir / "trainable_weights.pt", map_location="cpu")
    m = spss_pcbm(bb.normalizer, bank, bb.backbone_model, "simpool", False, sd["classifier.1.weight"].shape[0])
    missing = m.load_state_dict(sd, strict=False)
    # the released file stores the head only as classifier.1 (nec_concepts_projection is the same module)
    assert not [k for k in missing.missing_keys if not k.startswith(("backbone", "nec_concepts_projection"))], missing
    m = m.to("cuda"); m.eval()
    os.chdir(REPO)
    lin = m.classifier[1]
    K = lin.weight.shape[1]
    art = (lin.weight.float(), lin.bias.float(), torch.zeros(1, K, device="cuda"), torch.ones(1, K, device="cuda"))
    return m, art


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(CONCEPT_SET))
    ap.add_argument("--backbone", default="vitb16", choices=("vitb16", "rn18", "rn18_released"))
    ap.add_argument("--surgery", action="store_true")
    ap.add_argument("--shown", action="store_true", help="per condition: top-k by contribution to the PREDICTED class (what the user sees), class map of the predicted class; output <family>_shown")
    ap.add_argument("--conds", default=None, help="comma-separated subset of conditions (default: all)")
    ap.add_argument("--concept-source", default=None, choices=("clean", "corrupted"), help="E11: default = config concept_source; corrupted = per-condition top-5 by contribution to the predicted class (= --shown selection) -> <family>/maps_corrupted/")
    a_ = ap.parse_args()
    corrupted = C.concept_source(a_.concept_source) == "corrupted"
    assert not (corrupted and (a_.surgery or a_.backbone != "vitb16"))
    a_.shown = a_.shown or corrupted
    ds = a_.dataset
    assert not (a_.backbone.startswith("rn18") and (a_.surgery or ds != "cub"))
    M = C.meta(ds)
    ids, y = M["ids"], torch.tensor(M["y"]["slcbm"])
    md = Path(M["model_dir"]["slcbm"])
    XF.set_dataset(ds, CONCEPT_SET[ds])
    assert md.parent == XF.EXP, (md, XF.EXP)
    deployed = yaml.safe_load((XF.EXP / "config.yaml").read_text())["deployed_seed"]
    assert md.name == f"model_seed{deployed}", md
    os.environ.setdefault("DCBM_CUB_DIR", "/nonexistent")       # load_model sets a CUB constant; unused here
    art = tuple(torch.load(md / f"{n}.pt").float().cuda() for n in ("W_g", "b_g", "proj_mean", "proj_std"))
    W, sd = art[0], art[3].reshape(-1)
    m = XF.load_model(deployed, "_paper")
    lg = None
    fam_out = "slcbm"
    if a_.backbone == "rn18":
        fam_out, arr0, best = "slcbm_rn18", C.pixels(ds, "clean"), None
        for seed in (0, 1, 2):
            m_, art_ = load_rn18(seed)
            acc = float(torch.cat([forward(m_, arr0[s:s + B], art_)[3].argmax(1).cpu() for s in range(0, len(ids), B)]).eq(y).float().mean())
            print(f"[rn18] seed {seed} clean acc on the RQ2 population {acc:.4f}", flush=True)
            if best is None or acc > best[0]:
                best = (acc, seed, m_, art_)
        _, seed, m, art = best
        W, sd = art[0], art[3].reshape(-1)
        md = XF.EXP / f"rn18_seed{seed}"
    elif a_.backbone == "rn18_released":
        m, art = load_rn18(None)
        W, sd, md, fam_out = art[0], art[3].reshape(-1), RELEASED_RN18, "slcbm_released"
    elif a_.surgery:
        from attribution.legrad_clip import LeGradCLIP
        fam_out, lg = "slcbm_surgery", LeGradCLIP(m.backbone)
        os.chdir(REPO)
    gamma = m.classifier[0].weight.float()
    if a_.shown:
        assert fam_out == "slcbm"; fam_out = "slcbm_shown"
    out = C.out_dir(ds, "slcbm", "maps_corrupted") if corrupted else C.out_dir(ds, fam_out)
    clean_p = out / "clean.pt"
    if a_.shown:
        sel_con = sel_act = None
    elif a_.surgery:
        d0 = torch.load(C.out_dir(ds, "slcbm") / "clean.pt")
        sel_con, sel_act = d0["concepts"], d0["concepts_act"]
    elif clean_p.exists():
        d0 = torch.load(clean_p)
        sel_con, sel_act = d0["concepts"], d0["concepts_act"]
    else:
        arr = C.pixels(ds, "clean")
        a0 = torch.cat([forward(m, arr[s:s + B], art)[2] for s in range(0, len(ids), B)])
        sel_con, sel_act = C.select_v2(W, y.cuda(), a0)
    skip_clean_gate = C.CFG["datasets"][ds].get("clean_crop") == "resize256_center224"
    for cond in (["clean"] if a_.backbone == "rn18_released" else (a_.conds.split(",") if a_.conds else M["conditions"])):
        dst = out / f"{cond}.pt"
        if dst.exists():
            continue
        arr = C.pixels(ds, cond)
        r = {k: [] for k in ("pred", "prob_y", "prob_y_masked", "contrib", "maps", "maps_act", "class_map", "z")}
        sc, sa = [], []
        for s in range(0, len(ids), B):
            xb, yb = arr[s:s + B].copy(), y[s:s + B].cuda()
            z, tok, av, lo = forward(m, xb, art, lg)
            pr = lo.argmax(1)
            wrow = C.class_weights(W, pr if a_.shown else yb)
            if a_.shown:
                ic, ia = C.topk(wrow * av).cuda(), C.topk(av).cuda()
                sc.append(ic.cpu()); sa.append(ia.cpu())
            else:
                ic, ia = sel_con[s:s + B].cuda(), sel_act[s:s + B].cuda()
            r["pred"].append(pr.cpu()); r["prob_y"].append(C.prob_of(lo, yb)); r["z"].append(z.float().cpu())
            r["contrib"].append((wrow.gather(1, ic) * av.gather(1, ic)).cpu())
            for key, idx in (("maps", ic), ("maps_act", ia)):
                mp = tok.gather(2, idx[:, None, :].expand(-1, tok.shape[1], -1)).permute(0, 2, 1)   # [b,k,196]
                g = int(round(tok.shape[1] ** 0.5))
                r[key].append(C.maxabs(mp.reshape(len(xb), -1, g, g)))
            v = gamma * wrow / sd
            cm = torch.einsum("bpk,bk->bp", tok, v - v.mean(1, keepdim=True)).reshape(len(xb), g, g)
            r["class_map"].append(C.maxabs(cm))
            r["prob_y_masked"].append(C.prob_of(forward(m, C.masked_uint8(xb, cm), art)[3], yb))
        z_all = torch.cat(r.pop("z"))
        gate = None
        if a_.backbone == "vitb16" and not C.gate_off(ds) and (cond != "clean" or not skip_clean_gate):
            unit = "clean_test" if cond == "clean" else "test:" + cond.rsplit("_s", 1)[0] + ":" + cond.rsplit("_s", 1)[1]
            gate = C.cos_min(z_all, XF.ref_z(unit, ids))
            assert gate >= C.CFG["gate_min_cos"], f"{cond}: z gate failed {gate:.6f}"
        C.save_v2(dst, r, ids, y, torch.cat(sc) if a_.shown else sel_con, torch.cat(sa) if a_.shown else sel_act, gate, str(md))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""SL-CBM forward on prepared pixels (added 2026-10-04). Runs in the sl-cbm env.

Deployed model = seed 0 trained with the paper defaults (seed0_paper/trainable_weights.pt).
Per image it saves:
  slcbm_c  [112]  pooled concept scores (simpool output, the concept prediction)
  slcbm_h  [112]  LayerNorm(slcbm_c): what the linear head reads (family-core input)
  logits   [200]
and checks the CLIP CLS embedding of the same forward against the cached OpenAI z of those
pixels (z gate, cos >= 0.9999). Output layout follows feature_family:
  DATA_DIR/slcbm_feats/cub/{clean_<split>.pt, cells/<c>_s<s>.pt, train_cells/<c>_sev<s>.pt}
    = {image_ids, classes, slcbm_c, slcbm_h, logits, gate_cos_min}

    python extract_features.py --px $TMPDIR/px --unit test:fog:3
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SLCBM = Path(os.environ.get("SLCBM_REPO", Path(__file__).resolve().parents[2] / "third_party" / "sl-cbm"))
DATA = REPO / "data"
# Per-dataset paths (skin sets added 2026-10-07; CUB unchanged). Set by main() from --dataset.
DS = "cub"
OUT = DATA / "slcbm_feats" / "cub"
TRAIN_Z = DATA / "cfm_features" / "cub" / "train_cells" / "openai_z"
TEST_Z = REPO / "experiments" / "cub_lfcbm_genericity" / "corrupted_test"
EXP = HERE


VARIANT = "cub"   # path stem: <ds> paired, <ds>_allconcepts for --concept-set all (ablation 2026-10-13)


def set_dataset(ds: str, concept_set: str = "paired") -> None:
    global DS, OUT, TRAIN_Z, TEST_Z, EXP, VARIANT
    if ds == "cub":
        return
    sfx = {"paired": "", "all": "_allconcepts", "values": "_valueconcepts",
           "llm": "_llmconcepts", "llm_nolab": "_llmconcepts_nolab"}[concept_set]  # LLM list (2026-10-24)
    VARIANT = ds + sfx
    DS, OUT = ds, DATA / "slcbm_feats" / VARIANT
    if os.environ.get("STAGE_P"):   # local-family decomposition (2026-10-13): stage input only, own tree
        OUT = DATA / "stage_p" / "slcbm" / ds
    TRAIN_Z = DATA / "cfm_features" / ds / "train_cells" / "openai_z"
    TEST_Z = REPO / "experiments" / f"{ds}_c_propagation" / "corrupted_test"
    EXP = REPO / "experiments" / f"{ds}_slcbm{sfx}"


def bank_path() -> Path:
    if DS == "cub":
        return DATA / "checkpoints" / "slcbm" / "concept_banks" / "multimodal_concept_openai_ViT-B-16_cub112.pkl"
    k = len(json.loads((DATA / "checkpoints" / "slcbm" / f"{VARIANT}_processed" / "attributes.json").read_text())["concepts"])
    return DATA / "checkpoints" / "slcbm" / "concept_banks" / f"multimodal_concept_openai_ViT-B-16_{VARIANT}{k}.pkl"


def load_model(seed: int, tag: str):
    os.chdir(SLCBM)
    sys.path.insert(0, str(SLCBM))
    import importlib
    constants = importlib.import_module("utils.constants")
    constants.dataset_constants.CUB_DATA_DIR = os.environ["DCBM_CUB_DIR"]
    constants.dataset_constants.CUB_PROCESSED_DIR = str(DATA / "checkpoints" / "slcbm" / "cub_processed")
    from models.spss_cbm import spss_pcbm
    from utils.common_utils import load_backbone, load_concept_bank, backbone_configure, concept_bank_configure
    bank = load_concept_bank(concept_bank_configure(
        concept_bank=str(bank_path()),
        device="cuda"))
    bb = load_backbone(backbone_configure(backbone_name="open_clip:ViT-B-16-quickgelu",
                                          backbone_ckpt=str(DATA / "checkpoints" / "slcbm" / "open_clip_cache"),
                                          device="cuda"))
    sd = torch.load(EXP / f"seed{seed}{tag}" / "trainable_weights.pt", map_location="cpu")
    m = spss_pcbm(bb.normalizer, bank, bb.backbone_model, "simpool", False, sd["classifier.1.weight"].shape[0])
    missing = m.load_state_dict(sd, strict=False)
    assert not [k for k in missing.missing_keys if not k.startswith("backbone")], missing
    m = m.to("cuda")
    m.eval()          # spss_pcbm.train() returns None, so eval() cannot be chained
    return m


def ref_z(unit, ids):
    from cbm.dcbm.core import load_emb_split
    if unit.startswith("clean_"):
        sids, Z, _, _ = load_emb_split(DS, unit.split("_", 1)[1])
        r = {i: j for j, i in enumerate(sids)}
        return Z[[r[i] for i in ids]].float()
    k, c, s = unit.split(":")
    p = (TRAIN_Z / f"{c}_sev{s}.pt") if k == "train" else (TEST_Z / f"{c}_s{s}.pt")
    d = torch.load(p, map_location="cpu", weights_only=False)
    r = {i: j for j, i in enumerate(d.get("image_ids", d.get("ids")))}
    return d["clip_emb"][[r[i] for i in ids]].float()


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
    ap.add_argument("--seed", type=int, default=None, help="default: config deployed_seed")
    ap.add_argument("--tag", default="_paper")
    ap.add_argument("--dataset", default="cub", choices=("cub", "skincon", "derm7pt"))
    ap.add_argument("--concept-set", default="paired", choices=("paired", "all", "values", "llm", "llm_nolab"))
    a = ap.parse_args()
    set_dataset(a.dataset, a.concept_set)
    sys.path.insert(0, str(REPO / "src"))
    if a.dataset == "cub" and os.environ.get("STAGE_P"):
        global OUT
        OUT = DATA / "stage_p" / "slcbm" / "cub"
    dst = out_path(a.unit)
    import yaml
    deployed = yaml.safe_load((EXP / "config.yaml").read_text())["deployed_seed"]
    a.seed = deployed if a.seed is None else a.seed
    if a.seed != deployed:   # non-deployed seeds go to a side folder, never the family tree
        dst = OUT / f"seed{a.seed}" / dst.relative_to(OUT)
    if dst.exists():
        print(f"[skip] {dst}")
        return
    name = a.unit.replace(":", "_")
    arr = np.load(Path(a.px) / f"{name}.npy", mmap_mode="r")
    meta = json.loads((Path(a.px) / f"{name}.json").read_text())
    m = load_model(a.seed, a.tag)
    cs, hs, lgs, zs, ps = [], [], [], [], []
    for i in range(0, len(arr), 128):
        x = torch.from_numpy(np.ascontiguousarray(arr[i:i + 128])).permute(0, 3, 1, 2).float().div(255).cuda()
        z, tok = m.backbone.encode_image(m.normalizer(x))
        if os.environ.get("STAGE_P"):   # p = [mean of the patch tokens the concept layer reads, z (its query)]
            assert tok.dim() == 3 and tok.shape[1] == 196, tok.shape
            ps.append(torch.cat([tok.float().mean(1), z.float()], 1).cpu())
            zs.append(z.float().cpu())
            continue
        c = m.encode_as_concepts(x)
        h = m.classifier[0](c)
        cs.append(c.cpu())
        hs.append(h.cpu())
        lgs.append(m.classifier[1](h).cpu())
        zs.append(z.float().cpu())
    cos = F.cosine_similarity(torch.cat(zs), ref_z(a.unit, meta["ids"]), dim=1)
    assert cos.min() >= 0.9999, f"{a.unit}: z gate failed, min cos {cos.min():.6f}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.environ.get("STAGE_P"):
        torch.save({"image_ids": meta["ids"], "classes": meta["classes"], "p": torch.cat(ps),
                    "p_def": "[mean over 196 patch tokens (open_clip output_tokens, 768-d), z (512-d)]",
                    "gate_cos_min": float(cos.min())}, dst)
        print(f"[unit] {a.unit} n={len(meta['ids'])} p={tuple(torch.cat(ps).shape)} gate={cos.min():.6f}", flush=True)
        return
    torch.save({"image_ids": meta["ids"], "classes": meta["classes"], "slcbm_c": torch.cat(cs),
                "slcbm_h": torch.cat(hs), "logits": torch.cat(lgs), "gate_cos_min": float(cos.min())}, dst)
    print(f"[unit] {a.unit} n={len(meta['ids'])} gate={cos.min():.6f}", flush=True)


if __name__ == "__main__":
    main()

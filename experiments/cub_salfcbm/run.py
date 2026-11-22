#!/usr/bin/env python
"""SALF-CBM on CUB, trained from the paper (added 2026-10-03).

Architecture validated against the authors' released checkpoint
(experiments/imagenet_salfcbm_equivalence: identical predictions; released statistics
match a 7x7 grid with softmax pooling). Training follows the paper + LF-CBM, whose concept
list and regularization it reuses ("same initial concept list and regularization
parameters alpha and lambda as [LF-CBM]"):

  prep      backbone feature maps, bilinearly resized to the 7x7 grid, for train/val/test;
            CLIP ViT-B/16 red-circle local targets (r=32, width 2, 7x7) for train/val on the
            LF-CBM CUB concepts surviving LF-CBM's clip cutoff (0.26).
  concepts  1x1-conv bottleneck W_c trained with LF-CBM's cubic-cosine objective over every
            (image, grid location) sample (= paper eq. L_CBL), Adam 1e-3, batch 50k samples,
            1000 steps, early stop on val; interpretability cutoff 0.45 on val (LF-CBM).
  head      softmax spatial pooling -> train standardization -> GLM-SAGA sparse head
            (LF-CBM CUB: lam 2e-4, alpha 0.99, step 0.1, batch 256, 5000 iters).

Backbones: resnet18_cub (paper's CUB setting; reproduction gate 74.35% sparse),
clip_vitb16 (OpenAI CLIP ViT-B/16 patch tokens [+ CLS], the paper's Appendix B variant) and
vit_b16_in (ImageNet-supervised HF google/vit-base-patch16-224, App. B's backbone; ImageNet only).

    python run.py --backbone resnet18_cub --stage prep      (DCBM_CUB_DIR = staged tree)
"""
from __future__ import annotations

import os
import argparse
import json
import random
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
from datasets.paths import DATA_DIR  # noqa: E402
from cbm.salfcbm.model import spatial_pool  # noqa: E402

LFCBM = Path(os.environ.get("LFCBM_REPO", Path.home() / "Label-free-CBM"))
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


DATASET = "cub"                # --dataset (skin sets added 2026-10-07); cub keeps every path unchanged


def exp_dir() -> Path:
    return HERE if DATASET == "cub" else REPO / "experiments" / f"{DATASET}_salfcbm"


def model_dir(a) -> Path:
    cc = ("" if CLIP_CUTOFF_OVERRIDE is None else f"_cc{CLIP_CUTOFF_OVERRIDE:g}") + \
         ("" if TARGET_MODE == "crop" else f"_t{TARGET_MODE}") + ("" if BATCH_MODE == "sample" else f"_b{BATCH_MODE}")
    return exp_dir() / a.backbone / (f"seed{a.seed}" + cc + (f"_interp-{a.interp}" if a.interp else "")
                                + ("_fixedsteps" if getattr(a, "no_early_stop", False) else ""))


def cfg_load():
    return yaml.safe_load((HERE / "config.yaml").read_text())


CLIP_CUTOFF_OVERRIDE = None    # set from --clip-cutoff (H3 diagnostic, 2026-10-04)
TARGET_MODE = "crop"           # --target-mode full: H4 rendering (full original image, CLIP preprocess)
BATCH_MODE = "sample"          # --batch-mode image: H5 (whole images per concept-layer batch)


def cache_dir(backbone: str) -> Path:
    tag = ("" if CLIP_CUTOFF_OVERRIDE is None else f"_cc{CLIP_CUTOFF_OVERRIDE:g}") + \
          ("" if TARGET_MODE == "crop" else f"_t{TARGET_MODE}")
    d = DATA_DIR / "salfcbm" / DATASET / (backbone + tag)
    d.mkdir(parents=True, exist_ok=True)
    return d


def split_rows(split: str):
    from cbm.dcbm.core import load_emb_split
    ids, Z, y, classes = load_emb_split(DATASET, split)
    return list(ids), Z, y, classes


def crops(ids, y, classes):
    """Resize256+CenterCrop224 uint8 crops (LF-CBM CUB preprocessing == our cell pipeline)."""
    if DATASET != "cub":   # skin sets: derm7pt.data.clean_image, == the shared cell producer
        from cbm.cfm.pixels import load_clean
        return load_clean(DATASET, "train", list(ids), [classes[int(c)] for c in y])
    from corruptions.cub_corruption_eval import _cub_clean_image
    return np.stack([_cub_clean_image(i, classes[int(c)]) for i, c in zip(ids, y)])


class Backbone:
    def __init__(self, name: str, grid: int, device: str, vit_cls: bool):
        self.name, self.grid, self.dev, self.vit_cls = name, grid, device, vit_cls
        if name == "resnet18_cub":
            from pytorchcv.model_provider import get_model as ptcv_get_model
            m = ptcv_get_model("resnet18_cub", pretrained=True).to(device).eval()
            self.net = torch.nn.Sequential(*list(m.features.children())[:-1])   # drop final_pool
            self.mean, self.std = IMNET_MEAN, IMNET_STD
        elif name == "clip_vitb16":
            from attribution.legrad_clip import CLIP_MEAN, CLIP_STD, LeGradCLIP
            from corruptions.corruption_eval import _load_clip
            self.lg = LeGradCLIP(_load_clip(device, "ViT-B/16")[0])
            self.mean, self.std = CLIP_MEAN, CLIP_STD
        elif name == "vit_b16_in":   # App. B "ViT-B/16 pre-trained on ImageNet"; HF as the authors' RN50
            from transformers import ViTModel
            self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224", add_pooling_layer=False).to(device).eval()
            self.mean, self.std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
        else:
            raise ValueError(name)

    @torch.no_grad()
    def __call__(self, imgs: np.ndarray) -> torch.Tensor:
        """uint8 [B,224,224,3] -> feature map resized to the grid [B,D,grid,grid]."""
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().div(255).to(self.dev)
        x = (x - torch.tensor(self.mean, device=self.dev).view(1, 3, 1, 1)) / torch.tensor(self.std, device=self.dev).view(1, 3, 1, 1)
        if self.name == "resnet18_cub":
            f = self.net(x)
        elif self.name == "vit_b16_in":   # last_hidden_state = after the final layernorm, as CLIP ln_post
            t = self.vit(pixel_values=x).last_hidden_state                       # [B,197,768]
            p = t[:, 1:].transpose(1, 2).reshape(len(x), t.shape[-1], 14, 14)
            f = torch.cat([p, t[:, :1].transpose(1, 2).unsqueeze(-1).expand(-1, -1, 14, 14)], 1) if self.vit_cls else p
        else:   # CLIP ViT: transformer output tokens after ln_post (pre-proj), patches -> 14x14
            lg = self.lg
            h = lg._stem(x)
            from attribution.legrad_clip import _attn
            for blk in lg.vis.transformer.resblocks:
                a, _ = _attn(blk, h)
                h = h + a
                h = h + blk.mlp(blk.ln_2(h))
            t = lg.vis.ln_post(h.permute(1, 0, 2))                               # [B,197,768]
            p = t[:, 1:].transpose(1, 2).reshape(len(x), t.shape[-1], 14, 14)
            f = torch.cat([p, t[:, :1].transpose(1, 2).unsqueeze(-1).expand(-1, -1, 14, 14)], 1) if self.vit_cls else p
        return F.interpolate(f, size=(self.grid, self.grid), mode="bilinear", align_corners=False)


def stage_prep(a, cfg):
    import clip
    dev, cd = "cuda", cache_dir(a.backbone)
    c = cfg["concepts"]
    bb = Backbone(a.backbone, c["grid"], dev, cfg["vit_cls"])
    cm, clip_pre = clip.load("ViT-B/16", device=dev, jit=False)
    cm.eval()
    cset = LFCBM / cfg["concept_set"] if DATASET == "cub" else \
        REPO / "experiments" / f"{DATASET}_concepts" / f"{DATASET}_filtered.txt"   # LLM lists (gpt-oss + Qwen)
    names = [x for x in cset.read_text().split("\n") if x.strip()]
    with torch.no_grad():
        T = torch.cat([cm.encode_text(clip.tokenize(names[s:s + 256]).to(dev)).float() for s in range(0, len(names), 256)])
    T = T / T.norm(dim=-1, keepdim=True)
    # LF-CBM clip cutoff on global CLIP image features of train (top-5 mean > cutoff)
    _, Ztr, _, _ = split_rows("train")
    Zn = (Ztr / Ztr.norm(dim=-1, keepdim=True)).to(dev)
    cut = c["clip_cutoff"] if CLIP_CUTOFF_OVERRIDE is None else CLIP_CUTOFF_OVERRIDE
    keep = ((Zn @ T.t()).topk(5, dim=0).values.mean(0) > cut).cpu()
    names = [n for n, k in zip(names, keep) if k]
    T = T[keep.to(dev)]
    (cd / "concepts_clipcut.json").write_text(json.dumps(names))
    _, Zva, _, _ = split_rows("val")
    torch.save(((Zva / Zva.norm(dim=-1, keepdim=True)).to(dev) @ T.t()).cpu(), cd / "val_global_clip.pt")
    print(f"[prep] clip cutoff {cut}: {len(names)} concepts", flush=True)
    from cbm.salfcbm.targets import local_targets, local_targets_full
    from datasets.paths import cub_dir
    from PIL import Image
    for split in ("train", "val", "test"):
        dst = cd / f"{split}.pt"
        if dst.exists():
            continue
        ids, _, y, classes = split_rows(split)
        feats, targ, t0 = [], [], time.time()
        for s in range(0, len(ids), 64):
            im = crops(ids[s:s + 64], y[s:s + 64], classes)
            feats.append(bb(im).flatten(2).half().cpu())
            if split != "test":
                if TARGET_MODE == "full":
                    origs = [Image.open(cub_dir() / "images" / classes[int(cl)] / i).convert("RGB")
                             for i, cl in zip(ids[s:s + 64], y[s:s + 64])]
                    targ.append(local_targets_full(cm, clip_pre, origs, T, grid=c["grid"], radius=c["radius"], device=dev))
                else:
                    targ.append(local_targets(cm, im, T, grid=c["grid"], radius=c["radius"], device=dev))
        blob = {"ids": ids, "y": y, "feat": torch.cat(feats)}
        if targ:
            blob["target"] = torch.cat(targ)
        torch.save(blob, dst)
        print(f"[prep] {split}: feat {tuple(blob['feat'].shape)} "
              f"{'target ' + str(tuple(blob['target'].shape)) if targ else ''} ({time.time() - t0:.0f}s)", flush=True)


def stage_concepts(a, cfg):
    sys.path.insert(0, str(LFCBM))
    from similarity import cos_similarity_cubed_single
    dev, cd, c = "cuda", cache_dir(a.backbone), cfg["concepts"]
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    names = json.loads((cd / "concepts_clipcut.json").read_text())
    tr, va = torch.load(cd / "train.pt"), torch.load(cd / "val.pt")
    flat = lambda t: t.permute(0, 2, 1).reshape(-1, t.shape[1]).float()          # [N*HW, D|M]
    Xtr, Ptr, Xva, Pva = flat(tr["feat"]), flat(tr["target"]), flat(va["feat"]).to(dev), flat(va["target"]).to(dev)
    proj = torch.nn.Linear(Xtr.shape[1], len(names), bias=False).to(dev)
    opt = torch.optim.Adam(proj.parameters(), lr=c["lr"])
    idx = list(range(len(Xtr)))
    best, best_w = float("inf"), None
    for step in range(c["proj_steps"]):
        if BATCH_MODE == "image":     # H5: whole images (all grid locations) per batch
            hw = c["grid"] ** 2
            imgs = random.sample(range(len(idx) // hw), k=min(c["proj_batch_size"] // hw, len(idx) // hw))
            b = torch.LongTensor([i * hw + j for i in imgs for j in range(hw)])
        else:
            b = torch.LongTensor(random.sample(idx, k=min(c["proj_batch_size"], len(idx))))
        loss = -torch.mean(cos_similarity_cubed_single(Ptr[b].to(dev), proj(Xtr[b].to(dev))))
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % 50 == 0 or step == c["proj_steps"] - 1:
            with torch.no_grad():
                vl = -torch.mean(cos_similarity_cubed_single(Pva, proj(Xva))).item()
            if a.no_early_stop:                       # fixed schedule: keep the last step
                best, best_w = vl, proj.weight.detach().clone()
                continue
            if step == 0 or vl < best:
                best, best_w = vl, proj.weight.detach().clone()
                print(f"[proj] step {step} val_sim {-vl:.4f}", flush=True)
            else:
                print(f"[proj] early stop at step {step}", flush=True)
                break
    proj.weight.data = best_w
    # interpretability cutoff (paper: unspecified where/whether; added as an option 2026-10-03):
    #   spatial = cos^3 over (image, location) val samples; pooled = cos^3 between softmax-pooled
    #   concept scores and CLIP's global image-concept similarity (LF-CBM's own setting); none.
    mode = a.interp or c.get("interp_mode", "spatial")
    with torch.no_grad():
        if mode == "spatial":
            sim = cos_similarity_cubed_single(Pva, proj(Xva)).cpu()
        elif mode == "pooled":
            g = c["grid"]
            Fva = va["feat"].float().to(dev)                                       # [N,D,HW]
            maps = torch.einsum("bdp,md->bmp", Fva, proj.weight).reshape(len(Fva), -1, g, g)
            pooled = spatial_pool(maps, cfg["pooling"])
            Zg = torch.load(cache_dir(a.backbone) / "val_global_clip.pt").to(dev)  # [N,M] global CLIP sims
            sim = cos_similarity_cubed_single(Zg, pooled).cpu()
        else:
            sim = torch.ones(len(names))
    keep = sim > (c["interpretability_cutoff"] if mode != "none" else -1)
    names = [n for n, k in zip(names, keep) if k]
    W_c = best_w[keep.to(dev)].cpu()
    md = model_dir(a)
    md.mkdir(parents=True, exist_ok=True)
    torch.save(W_c, md / "W_c.pt")
    (md / "concepts.txt").write_text("\n".join(names))
    json.dump({"val_sim": -best, "n_concepts": len(names), "interpretability_cutoff": c["interpretability_cutoff"],
               "interp_mode": mode},
              open(md / "concepts_meta.json", "w"), indent=1)
    print(f"[concepts] {len(names)} concepts after interpretability cutoff", flush=True)


def stage_head(a, cfg):
    md = model_dir(a)
    res, arts = _fit_head(a, cfg, torch.load(md / "W_c.pt"))
    for k, v in arts.items():
        torch.save(v, md / f"{k}.pt")
    (md / "head_meta.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def _fit_head(a, cfg, W_c):
    """Softmax-pool W_c maps, standardize on train, GLM-SAGA head; returns (metrics, tensors)."""
    sys.path.insert(0, str(LFCBM))
    from glm_saga.elasticnet import IndexedTensorDataset, glm_saga
    from torch.utils.data import DataLoader, TensorDataset
    dev, cd, h = "cuda", cache_dir(a.backbone), cfg["head"]
    torch.manual_seed(a.seed)
    W_c = W_c.to(dev)
    pooled = {}
    for split in ("train", "val", "test"):
        d = torch.load(cd / f"{split}.pt")
        g = cfg["concepts"]["grid"]
        with torch.no_grad():
            out = []
            for s in range(0, len(d["feat"]), 512):
                f = d["feat"][s:s + 512].float().to(dev)                              # [b,D,HW]
                maps = torch.einsum("bdp,md->bmp", f, W_c).reshape(len(f), -1, g, g)
                out.append(spatial_pool(maps, cfg["pooling"]).cpu())
        pooled[split] = (torch.cat(out), d["y"])
    mu, sd = pooled["train"][0].mean(0, keepdim=True), pooled["train"][0].std(0, keepdim=True)
    norm = lambda x: (x - mu) / sd
    Xtr, ytr = norm(pooled["train"][0]), pooled["train"][1]
    Xva, yva = norm(pooled["val"][0]), pooled["val"][1]
    C = int(ytr.max()) + 1
    linear = torch.nn.Linear(Xtr.shape[1], C).to(dev)
    linear.weight.data.zero_()
    linear.bias.data.zero_()
    tr_loader = DataLoader(IndexedTensorDataset(Xtr, ytr), batch_size=h["batch_size"], shuffle=True)
    va_loader = DataLoader(TensorDataset(Xva, yva), batch_size=h["batch_size"], shuffle=False)
    outp = glm_saga(linear, tr_loader, h["step_size"], h["n_iters"], h["alpha"], epsilon=1, k=1,
                    val_loader=va_loader, do_zero=False, metadata={"max_reg": {"nongrouped": h["lam"]}},
                    n_ex=len(Xtr), n_classes=C)
    W_g, b_g = outp["path"][0]["weight"].cpu(), outp["path"][0]["bias"].cpu()
    acc = lambda X, y: float(((norm(X) @ W_g.t() + b_g).argmax(1) == y).float().mean())
    res = {"seed": a.seed, "backbone": a.backbone, "dataset": DATASET, "n_concepts": int(W_c.shape[0]),
           "val_top1": acc(*pooled["val"]), "test_top1": acc(*pooled["test"]),
           "nnz_frac": float((W_g != 0).float().mean()), "head": h, "pooling": cfg["pooling"],
           "gate": cfg["gate"].get(a.backbone)}
    if C == 2:   # binary skin sets: AUROC (class 0 positive) + balanced accuracy
        from sklearn.metrics import balanced_accuracy_score, roc_auc_score
        for sp in ("val", "test"):
            X, y = pooled[sp]
            lg = norm(X) @ W_g.t() + b_g
            res[f"{sp}_auc"] = float(roc_auc_score((y == 0).numpy(), (lg[:, 0] - lg[:, 1]).numpy()))
            res[f"{sp}_bal_acc"] = float(balanced_accuracy_score(y.numpy(), lg.argmax(1).numpy()))
    return res, {"W_g": W_g, "b_g": b_g, "proj_mean": mu, "proj_std": sd}


SWEEP_STEPS = (0, 5, 10, 20, 30, 50, 100, 200, 400, 700, 1000)


def stage_ckpt_sweep(a, cfg):
    """Concept-layer checkpoint sweep (added 2026-10-17, supervisor observation: accuracy peaks
    after ~20 CBL steps). One fixed-schedule CBL run (no early stop, all concepts) snapshots W_c at
    SWEEP_STEPS (0 = random init); each snapshot gets the standard head. Logs val_sim (CBL
    objective on val), val/test top-1 and head sparsity per step. Resumable: snapshots and per-step
    results are skipped if present; stops before a head fit that would overrun --budget-min."""
    sys.path.insert(0, str(LFCBM))
    from similarity import cos_similarity_cubed_single
    t_start, dev, cd, c = time.time(), "cuda", cache_dir(a.backbone), cfg["concepts"]
    out = model_dir(a).parent / f"ckpt_sweep_seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if not all((out / f"W_c_step{s}.pt").exists() for s in SWEEP_STEPS):
        random.seed(a.seed)
        torch.manual_seed(a.seed)
        tr, va = torch.load(cd / "train.pt"), torch.load(cd / "val.pt")
        flat = lambda t: t.permute(0, 2, 1).reshape(-1, t.shape[1]).float()
        Xtr, Ptr = flat(tr["feat"]), flat(tr["target"])
        Xva, Pva = flat(va["feat"]).to(dev), flat(va["target"]).to(dev)
        proj = torch.nn.Linear(Xtr.shape[1], Ptr.shape[1], bias=False).to(dev)
        opt = torch.optim.Adam(proj.parameters(), lr=c["lr"])
        hw, n = c["grid"] ** 2, len(Xtr)
        sims = {}
        for step in range(max(SWEEP_STEPS) + 1):
            if step in SWEEP_STEPS:      # snapshot BEFORE the update: step s = s updates applied
                with torch.no_grad():
                    sims[step] = torch.mean(cos_similarity_cubed_single(Pva, proj(Xva))).item()
                torch.save(proj.weight.detach().cpu().clone(), out / f"W_c_step{step}.pt")
                print(f"[sweep] step {step} val_sim {sims[step]:.4f}", flush=True)
            if step == max(SWEEP_STEPS):
                break
            if BATCH_MODE == "image":
                imgs = random.sample(range(n // hw), k=min(c["proj_batch_size"] // hw, n // hw))
                b = torch.LongTensor([i * hw + j for i in imgs for j in range(hw)])
            else:
                b = torch.LongTensor(random.sample(range(n), k=min(c["proj_batch_size"], n)))
            loss = -torch.mean(cos_similarity_cubed_single(Ptr[b].to(dev), proj(Xtr[b].to(dev))))
            loss.backward()
            opt.step()
            opt.zero_grad()
        (out / "val_sim.json").write_text(json.dumps(sims, indent=1))
        del Xtr, Ptr, Xva, Pva
    sims = {int(k): v for k, v in json.loads((out / "val_sim.json").read_text()).items()}
    per_head = None
    for s in SWEEP_STEPS:
        dst = out / f"step{s}.json"
        if dst.exists():
            continue
        if per_head and (time.time() - t_start + 1.3 * per_head) / 60 > a.budget_min:
            print(f"[sweep] budget reached before step {s}; resume in next segment", flush=True)
            return
        t0 = time.time()
        res, _ = _fit_head(a, cfg, torch.load(out / f"W_c_step{s}.pt"))
        res.update(cbl_step=s, val_sim=sims[s])
        dst.write_text(json.dumps(res, indent=1))
        per_head = time.time() - t0
        print(f"[sweep] step {s}: val_sim {sims[s]:.4f} val {res['val_top1']:.4f} test {res['test_top1']:.4f} "
              f"nnz {res['nnz_frac']:.3f} ({per_head:.0f}s)", flush=True)
    rows = [json.loads((out / f"step{s}.json").read_text()) for s in SWEEP_STEPS]
    keys = ("cbl_step", "val_sim", "val_top1", "test_top1", "nnz_frac")
    (out / "summary.json").write_text(json.dumps([{k: r[k] for k in keys} for r in rows], indent=1))
    print("[sweep] done ->", out / "summary.json", flush=True)


def _saga_head(Xtr, ytr, Xva, yva, lam, n_iters, h, dev):
    """GLM-SAGA sparse head (LF-CBM settings) on standardized features; returns W, b."""
    sys.path.insert(0, str(LFCBM))
    from glm_saga.elasticnet import IndexedTensorDataset, glm_saga
    from torch.utils.data import DataLoader, TensorDataset
    C = int(ytr.max()) + 1
    lin = torch.nn.Linear(Xtr.shape[1], C).to(dev)
    lin.weight.data.zero_()
    lin.bias.data.zero_()
    out = glm_saga(lin, DataLoader(IndexedTensorDataset(Xtr, ytr), batch_size=h["batch_size"], shuffle=True),
                   h["step_size"], n_iters, h["alpha"], epsilon=1, k=1,
                   val_loader=DataLoader(TensorDataset(Xva, yva), batch_size=h["batch_size"]),
                   do_zero=False, metadata={"max_reg": {"nongrouped": lam}}, n_ex=len(Xtr), n_classes=C)
    return out["path"][0]["weight"].cpu(), out["path"][0]["bias"].cpu()


def stage_diagnostics(a, cfg):
    """Locate the reproduction gap (added 2026-10-04). Uses the cached features/targets.
    (1) dense L2 head on our concepts vs the paper's non-sparse number;
    (2) sparse-head lam sweep + a longer solver;
    (3) control: plain LF-CBM on the same backbone (global pooled features, CLIP global
        targets, cos^3, LF-CBM cutoffs, same GLM-SAGA) vs LF-CBM's reported CUB number."""
    import clip
    sys.path.insert(0, str(LFCBM))
    from similarity import cos_similarity_cubed_single
    from references.core import fit_logistic
    dev, cd, h, c = "cuda", cache_dir(a.backbone), cfg["head"], cfg["concepts"]
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    md = model_dir(a)
    W_c = torch.load(md / "W_c.pt").to(dev)
    data = {s: torch.load(cd / f"{s}.pt") for s in ("train", "val", "test")}
    g = c["grid"]
    pooled = {}
    for s, d in data.items():
        with torch.no_grad():
            pooled[s] = torch.cat([spatial_pool(torch.einsum("bdp,md->bmp", d["feat"][i:i + 512].float().to(dev), W_c)
                                                .reshape(min(512, len(d["feat"]) - i), -1, g, g), cfg["pooling"]).cpu()
                                   for i in range(0, len(d["feat"]), 512)])
    mu, sd = pooled["train"].mean(0, keepdim=True), pooled["train"].std(0, keepdim=True)
    X = {s: (pooled[s] - mu) / sd for s in pooled}
    y = {s: data[s]["y"] for s in data}
    acc = lambda W, b, s: float(((X[s] @ W.t() + b).argmax(1) == y[s]).float().mean())
    res = {"model_dir": str(md), "n_concepts": int(W_c.shape[0]), "paper": {"sparse": 0.7435, "dense": 0.7621}}
    res["dense"] = {}
    for l2 in (1e-5, 1e-4, 1e-3):
        W, b = fit_logistic(X["train"], y["train"], int(y["train"].max()) + 1, l2=l2, seed=a.seed, device=dev, max_iter=1000)
        res["dense"][str(l2)] = acc(W.cpu(), b.cpu(), "test")
    print("[diag] dense", res["dense"], flush=True)
    res["sparse"] = {}
    for lam, iters in ((5e-5, 5000), (1e-4, 5000), (2e-4, 5000), (5e-4, 5000), (2e-4, 10000)):
        W, b = _saga_head(X["train"], y["train"], X["val"], y["val"], lam, iters, h, dev)
        res["sparse"][f"lam{lam}_it{iters}"] = {"test": acc(W, b, "test"), "nnz_frac": float((W != 0).float().mean())}
        print("[diag] sparse", lam, iters, res["sparse"][f"lam{lam}_it{iters}"], flush=True)
    # LF-CBM control on the same backbone
    names = json.loads((cd / "concepts_clipcut.json").read_text())
    cm, _ = clip.load("ViT-B/16", device=dev, jit=False)
    with torch.no_grad():
        T = torch.cat([cm.encode_text(clip.tokenize(names[i:i + 256]).to(dev)).float() for i in range(0, len(names), 256)])
    T = T / T.norm(dim=-1, keepdim=True)
    Zs = {s: split_rows(s)[1].float() for s in ("train", "val")}
    P = {s: (Zs[s] / Zs[s].norm(dim=-1, keepdim=True)).to(dev) @ T.t() for s in Zs}
    G = {s: data[s]["feat"].float().mean(-1) for s in data}                       # avg pool == final_pool
    proj = torch.nn.Linear(G["train"].shape[1], len(names), bias=False).to(dev)
    opt = torch.optim.Adam(proj.parameters(), lr=c["lr"])
    best, best_w = float("inf"), None
    for step in range(c["proj_steps"]):
        loss = -torch.mean(cos_similarity_cubed_single(P["train"], proj(G["train"].to(dev))))
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % 50 == 0 or step == c["proj_steps"] - 1:
            with torch.no_grad():
                vl = -torch.mean(cos_similarity_cubed_single(P["val"], proj(G["val"].to(dev)))).item()
            if step == 0 or vl < best:
                best, best_w = vl, proj.weight.detach().clone()
            else:
                break
    with torch.no_grad():
        sim = cos_similarity_cubed_single(P["val"], G["val"].to(dev) @ best_w.t()).cpu()
    keep = sim > c["interpretability_cutoff"]
    Wl = best_w[keep.to(dev)]
    A = {s: (G[s].to(dev) @ Wl.t()).cpu() for s in G}
    m2, s2 = A["train"].mean(0, keepdim=True), A["train"].std(0, keepdim=True)
    XA = {s: (A[s] - m2) / s2 for s in A}
    W, b = _saga_head(XA["train"], y["train"], XA["val"], y["val"], h["lam"], h["n_iters"], h, dev)
    res["lfcbm_control"] = {"paper_lfcbm_cub_sparse": 0.7431, "n_concepts": int(keep.sum()),
                            "test": float(((XA["test"] @ W.t() + b).argmax(1) == y["test"]).float().mean()),
                            "nnz_frac": float((W != 0).float().mean())}
    print("[diag] lfcbm control", res["lfcbm_control"], flush=True)
    (md / "diagnostics.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cub", choices=("cub", "skincon", "derm7pt"))
    ap.add_argument("--backbone", required=True, choices=("resnet18_cub", "clip_vitb16"))
    ap.add_argument("--stage", required=True, choices=("prep", "concepts", "head", "train", "diagnostics", "ckpt_sweep"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-mode", choices=("crop", "full"), default="crop")
    ap.add_argument("--batch-mode", choices=("sample", "image"), default="sample")
    ap.add_argument("--clip-cutoff", type=float, default=None,
                    help="override LF-CBM's clip cutoff (H3: -1 keeps all concepts); separate cache/model dirs")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="train the concept layer for the full proj_steps (val early stop is invalid when "
                         "the backbone was trained on the val images, e.g. pytorchcv resnet18_cub)")
    ap.add_argument("--interp", choices=("spatial", "pooled", "none"), default=None,
                    help="interpretability-cutoff variant (outputs to seed<s>_interp-<mode>/)")
    ap.add_argument("--budget-min", type=float, default=26.0,
                    help="ckpt_sweep: wall-clock budget per segment (minutes)")
    a = ap.parse_args()
    CLIP_CUTOFF_OVERRIDE = a.clip_cutoff
    DATASET = a.dataset
    TARGET_MODE, BATCH_MODE = a.target_mode, a.batch_mode
    cfg = cfg_load()
    if a.stage == "prep":
        stage_prep(a, cfg)
    if a.stage in ("concepts", "train"):
        stage_concepts(a, cfg)
    if a.stage in ("head", "train"):
        stage_head(a, cfg)
    if a.stage == "diagnostics":
        stage_diagnostics(a, cfg)
    if a.stage == "ckpt_sweep":
        stage_ckpt_sweep(a, cfg)

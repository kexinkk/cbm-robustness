#!/usr/bin/env python
"""SALF-CBM consumer of the shared pixel producer (added 2026-10-07). Project env.

Producer = experiments/cfm_features/make_pixels.py --config experiments/salfcbm_cells/pixels_config.yaml
(identical pixels to every other family's cells). Per unit writes, in the feature_family layout,
  <out_root>/<ds>/{clean_<split>.pt, cells/<c>_s<s>.pt, train_cells/<c>_sev<s>.pt, train_cells/clean_subset.pt}
  = {image_ids, classes, salf_c [N,K] fp16 (softmax-pooled concept maps = scaler input), logits [N,C],
     salf_z [N,D] fp16 (backbone global feature, ImageNet only: the encoder stage of the decomposition)}
Deployed model per dataset:
  --model-dir released (ImageNet only)  the authors' released ResNet-50 checkpoint
                   (~/show-and-tell/salf-cbm_models/imagenet) -> 12x12 -> W_c -> softmax pooling; pipeline
                   sanity row only (author 2026-10-07), written with --out-subdir imagenet_released_rn50
  --model-dir <dir>  our SALF-CBM (CLIP ViT-B/16 patch + CLS, 7x7, softmax): skin sets and the deployed
                   ImageNet model. Clean units (clean_*, train_clean_subset) are re-cropped here with
                   Resize(256)+CenterCrop(224) = the crop SALF trains on and the corrupted cells' pre-crop
                   (the producer's clean units are CLIP-style crops; identical for the skin sets)

    python extract.py --dataset derm7pt --px-root $PX --model-dir experiments/derm7pt_salfcbm/clip_vitb16/seed0_...
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from cbm.cfm.plan import iter_shards, load_cfg, out_path  # noqa: E402
from cbm.salfcbm.model import SALFCBM, spatial_pool  # noqa: E402

OFFICIAL = Path(os.environ.get("SALFCBM_REPO", Path.home() / "show-and-tell"))  # github.com/itaybenou/show-and-tell
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Released:
    """ImageNet: released RN50 checkpoint, forward of our verified SALFCBM on its feature maps."""
    def __init__(self):
        sys.path.insert(0, str(OFFICIAL))
        import cbm as official_cbm
        ck = OFFICIAL / "salf-cbm_models" / "imagenet"
        off = official_cbm.load_cbm(str(ck), "resnet50_imagenet", "cuda").eval()
        self.backbone = off.backbone
        W = {k: torch.load(ck / f"{k}.pt", map_location="cuda") for k in ("W_c", "W_g", "b_g", "proj_mean", "proj_std")}
        self.m = SALFCBM(W["W_c"], W["W_g"], W["b_g"], W["proj_mean"], W["proj_std"],
                         map_size=(12, 12), pooling="softmax").cuda().eval()
        self.mean = torch.tensor(IMNET_MEAN, device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor(IMNET_STD, device="cuda").view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, arr):
        x = torch.from_numpy(arr).cuda().permute(0, 3, 1, 2).float().div(255)
        f = self.backbone((x - self.mean) / self.std).last_hidden_state          # [B,2048,7,7]
        o = self.m(f)
        return o["concepts"], o["logits"], f.mean((2, 3))


class Ours:
    """Skin sets: our ViT-B/16 SALF-CBM (same forward as experiments/cub_salfcbm/extract_cells.py)."""
    def __init__(self, md: Path):
        import yaml
        sys.path.insert(0, str(REPO / "experiments" / "cub_salfcbm"))
        from run import Backbone
        cfg = yaml.safe_load((REPO / "experiments" / "cub_salfcbm" / "config.yaml").read_text())
        self.g, self.pool = cfg["concepts"]["grid"], cfg["pooling"]
        self.bb = Backbone("clip_vitb16", self.g, "cuda", cfg["vit_cls"])
        self.W_c = torch.load(md / "W_c.pt").float().cuda()
        self.mu, self.sd = torch.load(md / "proj_mean.pt").float().cuda(), torch.load(md / "proj_std.pt").float().cuda()
        self.W_g, self.b_g = torch.load(md / "W_g.pt").float().cuda(), torch.load(md / "b_g.pt").float().cuda()

    @torch.no_grad()
    def __call__(self, arr):
        f = self.bb(np.ascontiguousarray(arr)).flatten(2).half().float()     # fp16 as in training prep
        self.p = f.mean(-1)   # STAGE_P: grid mean of [patch tokens ; CLS], the concept layer's input (2026-10-13)
        maps = torch.einsum("bdp,md->bmp", f, self.W_c).reshape(len(f), -1, self.g, self.g)
        c = spatial_pool(maps, self.pool)
        return c, ((c - self.mu) / self.sd) @ self.W_g.t() + self.b_g, None


def _crop_path(p):
    from PIL import Image
    from torchvision import transforms as T
    with Image.open(p) as im:
        return np.asarray(T.Compose([T.Resize(256), T.CenterCrop(224)])(im.convert("RGB")))


def recrop_imagenet(unit, ids, wnids):
    """Resize(256)+CenterCrop(224) pixels of a clean ImageNet unit from the staged tree."""
    import multiprocessing as mp
    from datasets.paths import imagenet_image_path
    split = "test" if unit == "clean_test" else ("val" if unit == "clean_val" else "train")
    with mp.get_context("fork").Pool(12) as pool:
        return np.stack(pool.map(_crop_path, [imagenet_image_path(split, w, i) for i, w in zip(ids, wnids)], chunksize=16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "pixels_config.yaml"))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--px-root", required=True)
    ap.add_argument("--model-dir", default=None, help="deployed SALF-CBM dir, or 'released' (ImageNet RN50 sanity row)")
    ap.add_argument("--out-subdir", default=None, help="output dataset dir name (default: --dataset)")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    released = a.model_dir in (None, "released")
    assert not released or a.dataset == "imagenet", "released checkpoint exists for ImageNet only"
    model = Released() if released else Ours(REPO / a.model_dir)
    recrop = a.dataset == "imagenet" and not released
    px = Path(a.px_root)
    while not (px / "PLAN.json").exists():
        if (px / "FAILED").exists():
            raise RuntimeError((px / "FAILED").read_text())
        time.sleep(1)
    units = json.loads((px / "PLAN.json").read_text())
    print(f"[plan] {units}", flush=True)
    for unit in units:
        t1 = time.time()
        ids, classes, cs, lgs, zs, ps = [], [], [], [], [], []
        gen = iter_shards(px, unit)
        while True:
            try:
                arr, sid, scls = next(gen)
            except StopIteration as e:
                done = e.value
                break
            if recrop and (unit.startswith("clean_") or unit == "train_clean_subset"):
                arr = recrop_imagenet(unit, sid, scls)
            for s in range(0, len(arr), 128):
                c, lg, z = model(arr[s:s + 128])
                if os.environ.get("STAGE_P"):
                    ps.append(model.p.float().cpu())
                cs.append(c.half().cpu()); lgs.append(lg.float().cpu())
                if z is not None:
                    zs.append(z.half().cpu())
            ids += sid; classes += scls
        blob = {"image_ids": ids, "classes": classes, "salf_c": torch.cat(cs), "logits": torch.cat(lgs),
                "meta": {"unit": unit, "pixel_verify": done.get("verify"), "model_dir": a.model_dir or "released",
                         "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_s": time.time() - t1}}
        if zs:
            blob["salf_z"] = torch.cat(zs)
        if os.environ.get("STAGE_P"):   # local-family decomposition: keep only the stage input (own out_root)
            blob = {"image_ids": ids, "classes": classes, "p": torch.cat(ps), "salf_c": blob["salf_c"],
                    "logits": blob["logits"], "meta": blob["meta"],
                    "p_def": "grid mean of the 7x7 ViT-B/16 feature map [ln_post patch tokens ; CLS], 1536-d"}
        assert len(ids) == done["n"] == blob["salf_c"].shape[0] and torch.isfinite(blob["salf_c"].float()).all()
        if unit == "clean_test":
            cl = sorted(set(classes))
            y = torch.tensor([cl.index(k) for k in classes])
            lg = blob["logits"]
            msg = f"top-1 {float((lg.argmax(1) == y).float().mean()):.4f}"
            if lg.shape[1] == 2:
                from sklearn.metrics import roc_auc_score
                msg += f" AUROC {roc_auc_score((y == 0).numpy(), (lg[:, 0] - lg[:, 1]).numpy()):.4f}"
            print(f"[clean_test] {msg}", flush=True)
            blob["meta"]["clean_test"] = msg
        op = out_path(cfg, a.out_subdir or a.dataset, unit)
        op.parent.mkdir(parents=True, exist_ok=True)
        torch.save(blob, str(op) + ".tmp")
        os.replace(str(op) + ".tmp", op)
        print(f"[unit] {unit}: n={len(ids)} K={blob['salf_c'].shape[1]} ({time.time() - t1:.0f}s) -> {op}", flush=True)


if __name__ == "__main__":
    main()

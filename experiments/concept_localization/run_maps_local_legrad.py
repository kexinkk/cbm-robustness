#!/usr/bin/env python
"""RQ2 R2-1: LeGrad maps for the local families' own scores + a concept-free LeGrad baseline (added
2026-10-24). GPU.

Separates map method from model in the pair comparison (native local map vs LeGrad global map):
  salfcbm  LeGrad (LeGradCLIP.maps_fn) on SALF-CBM's pooled concept score c_k and its true-class logit,
           the SALF head applied to ln_post tokens of every layer from start_layer on. Project env.
  slcbm    same for SL-CBM (token_projection -> SimPool with the CAV query -> head). third_party/sl-cbm env; its
           open_clip ViT-B-16-quickgelu has the OpenAI weights and clip's layer names.
  random   LeGrad (LeGradCLIP.maps) along 5 fixed random unit directions in z (+ a 6th as "class map"),
           no model: what LeGrad localizes without any concept. pred = -1, probabilities NaN.
Concepts = the native run's clean top-5 by contribution (<ds>/<fam>/maps/clean.pt), so the two map
sources explain the same (image, concept) pairs. maps_act / concepts_act = maps / concepts (activation
top-5 not recomputed; ignore the act_* metrics of these sets). Gate: prediction agreement with the
native run per condition (>= 0.995) and, for SL-CBM, token identity with the model's own encode_image.
Output <ds>/{salfcbm_legrad,slcbm_legrad,legrad_random}/maps/<cond>.pt; compute_metrics.py unchanged.

    python run_maps_local_legrad.py --dataset cub --family salfcbm
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(HERE)]
import exp_common as C  # noqa: E402
from attribution.legrad_clip import LeGradCLIP, to_tensor  # noqa: E402

OUT_NAME = {"salfcbm": "salfcbm_legrad", "slcbm": "slcbm_legrad", "random": "legrad_random"}


def margin(lo: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    s = lo.gather(1, y[:, None])[:, 0]
    return s - lo.gather(1, (1 - y)[:, None])[:, 0] if lo.shape[1] == 2 else s


class SALF:
    """SALF-CBM (CLIP ViT-B/16, patch + broadcast CLS, 7x7, softmax pooling) on ln_post tokens."""

    def __init__(self, ds: str):
        sys.path.insert(0, str(REPO / "experiments" / "cub_salfcbm"))
        from corruptions.corruption_eval import _load_clip
        from cbm.salfcbm.model import spatial_pool
        self.pool_fn = spatial_pool
        md = Path(C.meta(ds)["model_dir"]["salfcbm"])
        scfg = yaml.safe_load((REPO / "experiments" / "cub_salfcbm" / "config.yaml").read_text())
        self.g, self.pool, self.cls = scfg["concepts"]["grid"], scfg["pooling"], scfg["vit_cls"]
        self.W = torch.load(md / "W_g.pt").float().cuda()
        self.b = torch.load(md / "b_g.pt").float().reshape(-1).cuda()
        self.W_c = torch.load(md / "W_c.pt").float().reshape(self.W.shape[1], -1).cuda()
        self.mu = torch.load(md / "proj_mean.pt").float().reshape(1, -1).cuda()
        self.sd = torch.load(md / "proj_std.pt").float().reshape(1, -1).cuda()
        self.lg = LeGradCLIP(_load_clip("cuda", "ViT-B/16")[0], start_layer=C.CFG["attribution"]["start_layer"])

    def norm(self, xb: np.ndarray) -> torch.Tensor:
        return to_tensor(xb, "cuda")

    def concepts(self, t: torch.Tensor) -> torch.Tensor:
        n = len(t)
        p = t[:, 1:].transpose(1, 2).reshape(n, t.shape[-1], 14, 14)
        f = torch.cat([p, t[:, :1].transpose(1, 2).unsqueeze(-1).expand(-1, -1, 14, 14)], 1) if self.cls else p
        f = F.interpolate(f, size=(self.g, self.g), mode="bilinear", align_corners=False)
        return self.pool_fn(torch.einsum("bdp,md->bmp", f.flatten(2), self.W_c).reshape(n, -1, self.g, self.g), self.pool)

    def logits(self, c: torch.Tensor) -> torch.Tensor:
        return ((c - self.mu) / self.sd) @ self.W.t() + self.b

    def check(self, x: torch.Tensor) -> None:
        pass


class SL:
    """SL-CBM (open_clip ViT-B-16-quickgelu, OpenAI weights) on ln_post tokens; third_party/sl-cbm env."""

    def __init__(self, ds: str):
        sys.path.insert(0, str(REPO / "experiments" / "cub_slcbm"))
        import extract_features as XF
        from run_maps_slcbm import CONCEPT_SET
        M = C.meta(ds)
        md = Path(M["model_dir"]["slcbm"])
        XF.set_dataset(ds, CONCEPT_SET[ds])
        deployed = yaml.safe_load((XF.EXP / "config.yaml").read_text())["deployed_seed"]
        assert md.name == f"model_seed{deployed}", md
        os.environ.setdefault("DCBM_CUB_DIR", "/nonexistent")
        self.W, self.b, self.mu, self.sd = (torch.load(md / f"{n}.pt").float().cuda() for n in ("W_g", "b_g", "proj_mean", "proj_std"))
        self.b = self.b.reshape(-1)
        self.m = XF.load_model(deployed, "_paper")
        os.chdir(REPO)
        self.lg = LeGradCLIP(self.m.backbone, start_layer=C.CFG["attribution"]["start_layer"])

    def norm(self, xb: np.ndarray) -> torch.Tensor:
        return self.m.normalizer(torch.from_numpy(np.ascontiguousarray(xb)).permute(0, 3, 1, 2).float().div(255).cuda())

    def concepts(self, t: torch.Tensor) -> torch.Tensor:
        m = self.m
        tc = m.token_projection(t[:, 1:])
        if m.concept_softmax:
            tc = F.softmax(tc, dim=2)
        emb = t[:, 0] @ self.lg.vis.proj
        return m.simpool(tc, (emb @ m.cavs.T).unsqueeze(1))

    def logits(self, c: torch.Tensor) -> torch.Tensor:
        return ((self.m.classifier[0](c) - self.mu) / self.sd) @ self.W.t() + self.b

    def check(self, x: torch.Tensor) -> None:
        """Tokens of our forward == the model's own encode_image patch tokens."""
        with torch.no_grad():
            _, ref = self.m.backbone.encode_image(x)
            ours = self.lg.tokens(x)[:, 1:]
        ref = ref.reshape(ours.shape)
        err = float((ours - ref).abs().max() / ref.abs().max())          # relative: TF32 / kernel order
        assert err < 1e-3, f"token mismatch {err}"
        print(f"[check] tokens vs encode_image: max rel. err {err:.2e}", flush=True)


def run_model(ds: str, fam: str) -> None:
    M = C.meta(ds)
    ids, y = M["ids"], torch.tensor(M["y"][fam])
    mdl = SALF(ds) if fam == "salfcbm" else SL(ds)
    native = C.HERE / ds / fam / "maps"
    sel = torch.load(native / "clean.pt")["concepts"]
    out = C.out_dir(ds, OUT_NAME[fam])
    B, k = C.CFG["batch_images"], C.CFG["concepts_per_image"]
    Wy = lambda yb: C.class_weights(mdl.W, yb)  # noqa: E731
    checked = False
    for cond in M["conditions"]:
        dst = out / f"{cond}.pt"
        if dst.exists():
            continue
        arr = C.pixels(ds, cond)
        r = {k_: [] for k_ in ("pred", "prob_y", "prob_y_masked", "contrib", "maps", "class_map")}
        for s in range(0, len(ids), B):
            xb, yb = arr[s:s + B].copy(), y[s:s + B].cuda()
            x = mdl.norm(xb)
            if not checked:
                mdl.check(x); checked = True
            with torch.no_grad():
                c = mdl.concepts(mdl.lg.tokens(x))
                lo = mdl.logits(c)
            ic = sel[s:s + B].cuda()
            a = (c - mdl.mu) / mdl.sd if fam == "salfcbm" else (mdl.m.classifier[0](c) - mdl.mu) / mdl.sd
            r["pred"].append(lo.argmax(1).cpu()); r["prob_y"].append(C.prob_of(lo, yb))
            r["contrib"].append((Wy(yb).gather(1, ic) * a.gather(1, ic)).cpu())
            flat = ic.reshape(-1)
            m_ = mdl.lg.maps_fn(x.repeat_interleave(k, dim=0),
                                lambda t: mdl.concepts(t).gather(1, flat[:, None])[:, 0])
            r["maps"].append(m_.reshape(len(xb), k, *m_.shape[1:]).half().cpu())
            cm = mdl.lg.maps_fn(x, lambda t: margin(mdl.logits(mdl.concepts(t)), yb))
            r["class_map"].append(cm.half().cpu())
            with torch.no_grad():
                lo_m = mdl.logits(mdl.concepts(mdl.lg.tokens(mdl.norm(C.masked_uint8(xb, cm)))))
            r["prob_y_masked"].append(C.prob_of(lo_m, yb))
        r = {k_: torch.cat(v) for k_, v in r.items()}
        ref_pred = torch.load(native / f"{cond}.pt")["pred"]
        agree = float((r["pred"] == ref_pred).float().mean())
        assert agree >= 0.995, f"{cond}: prediction agreement with native run {agree:.4f}"
        r["maps_act"] = r["maps"]
        C.save_v2(dst, r, ids, y, sel, sel, agree, M["model_dir"][fam])


def run_random(ds: str, n_dirs: int = 5, seed: int = 0) -> None:
    from corruptions.corruption_eval import _load_clip
    M = C.meta(ds)
    ids, y = M["ids"], torch.tensor(M["y"]["lfcbm"])
    lg = LeGradCLIP(_load_clip("cuda", "ViT-B/16")[0], start_layer=C.CFG["attribution"]["start_layer"])
    dirs = F.normalize(torch.randn(n_dirs + 1, 512, generator=torch.Generator().manual_seed(seed)), dim=-1).cuda()
    sel = torch.arange(n_dirs).expand(len(ids), -1).clone()
    out = C.out_dir(ds, OUT_NAME["random"])
    B = C.CFG["batch_images"]
    for cond in M["conditions"]:
        dst = out / f"{cond}.pt"
        if dst.exists():
            continue
        arr = C.pixels(ds, cond)
        maps, cms = [], []
        for s in range(0, len(ids), B):
            x = to_tensor(arr[s:s + B].copy(), "cuda")
            m_ = lg.maps(x.repeat_interleave(n_dirs, dim=0), dirs[:n_dirs].repeat(len(x), 1))
            maps.append(m_.reshape(len(x), n_dirs, *m_.shape[1:]).half().cpu())
            cms.append(lg.maps(x, dirs[n_dirs].expand(len(x), -1)).half().cpu())
        n = len(ids)
        r = {"pred": torch.full((n,), -1), "prob_y": torch.full((n,), math.nan), "prob_y_masked": torch.full((n,), math.nan),
             "contrib": torch.zeros(n, n_dirs), "maps": torch.cat(maps), "class_map": torch.cat(cms)}
        r["maps_act"] = r["maps"]
        C.save_v2(dst, r, ids, y, sel, sel, None, f"random z-directions, seed {seed}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--family", required=True, choices=sorted(OUT_NAME))
    a = ap.parse_args()
    run_random(a.dataset) if a.family == "random" else run_model(a.dataset, a.family)

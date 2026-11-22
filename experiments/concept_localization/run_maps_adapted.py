#!/usr/bin/env python
"""RQ2 R2-5: class maps after RQ3 adaptation (added 2026-10-25). GPU; project env
(dcbm / lfcbm / pcbm / salfcbm), third_party/sl-cbm env (slcbm), third_party/CFM env (cfm).

ReStd, CR, LPR and ReStd+refit act after the concept scores, so concept maps are unchanged by
construction and copied from the stock run (<ds>/<fam>/maps/<cond>.pt; locality, consistency and
impurity are therefore identical to stock). Only the class map, the prediction and AD change:
  global families  LeGrad along grad_z of the adapted true-class logit (margin on binary heads)
  local families   the native per-patch class map with the method's effective weight on raw concept k,
                   v = (A w_y) / s   (A = W_r for CR, else I; s = sd_cell for ReStd variants, else sd0;
                   w_y = the deployed or refit head row); SL-CBM: gamma v centred over concepts, as native
Adapters and ReStd cell statistics from prep_adapted.py (<ds>/adapt/<fam>.pt). Top-5 = the stock clean
run's (no re-selection). Conditions: clean + severity 3 and 5. Gate: the deployed head on our forward
reproduces the stock run's predictions (>= 0.995).
Output <ds>/<fam>_<method>/maps/<cond>.pt; compute_metrics.py --ref-set <fam> adds rho to the stock clean map.

    python run_maps_adapted.py --family lfcbm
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
sys.path[:0] = [str(REPO / "src"), str(HERE)]
import exp_common as C  # noqa: E402

METHODS = ("restd", "cr", "lpr", "restd_refit")
B = 32


def method_params(P: dict, method: str, cond: str):
    """-> (m, s, A, W, b): logits = (((raw - m) / s) @ A) @ W^T + b."""
    mu_c, sd_c = P["stats"][cond]
    K = P["W"].shape[1]
    eye = torch.eye(K)
    if method == "restd":
        return mu_c, sd_c, eye, P["W"], P["b"]
    if method == "cr":
        return P["mu0"], P["sd0"], P["W_r"], P["W"], P["b"]
    if method == "lpr":
        return P["mu0"], P["sd0"], eye, *P["lpr"]
    return mu_c, sd_c, eye, *P["restd_refit"]


def to_dev(t, dev="cuda"):
    return tuple(x.to(dev) for x in t)


def logits_of(raw, prm):
    m, s, A, W, b = prm
    return (((raw - m) / s) @ A) @ W.t() + b


def eff_weight(prm, y):
    """[n,K] effective weight of raw concept k in the true-class logit (margin on binary heads)."""
    m, s, A, W, b = prm
    return (C.class_weights(W, y) @ A.t()) / s


class Global:
    def __init__(self, ds, fam):
        from attribution.legrad_clip import LeGradCLIP, to_tensor
        from corruptions.corruption_eval import _load_clip
        from cbm.families import Family
        self.to_tensor = to_tensor
        self.F = Family(ds, fam, device="cuda")
        self.lg = LeGradCLIP(_load_clip("cuda", "ViT-B/16")[0], start_layer=C.CFG["attribution"]["start_layer"])

    def raw(self, xb):
        return self.F.core.raw_acts_from_emb(self.lg.encode(self.to_tensor(xb, "cuda")), self.F.art)

    def class_maps(self, xb, yb, prms):
        x = self.to_tensor(xb, "cuda")
        z = self.lg.encode(x)
        out = []
        for prm in prms:
            with torch.enable_grad():
                zz = z.detach().requires_grad_(True)
                lo = logits_of(self.F.core.raw_acts_from_emb(zz, self.F.art), prm)
                s = lo.gather(1, yb[:, None])
                if lo.shape[1] == 2:
                    s = s - lo.gather(1, (1 - yb)[:, None])
                d = torch.autograd.grad(s.sum(), zz)[0]
            out.append(self.lg.maps(x, d))
        return out


class Local:
    """Native forwards of the local families; per-patch maps of every concept + raw pooled vector."""

    def __init__(self, ds, fam):
        self.fam = fam
        md = Path(C.meta(ds)["model_dir"][fam])
        if fam == "salfcbm":
            sys.path.insert(0, str(REPO / "experiments" / "cub_salfcbm"))
            from run import Backbone
            from run_maps_salfcbm import forward
            scfg = yaml.safe_load((REPO / "experiments" / "cub_salfcbm" / "config.yaml").read_text())
            self.g, self.pool = scfg["concepts"]["grid"], scfg["pooling"]
            W = torch.load(md / "W_g.pt").float()
            self.art = (torch.load(md / "W_c.pt").float().reshape(W.shape[1], -1).cuda(), W.cuda(),
                        torch.load(md / "b_g.pt").float().reshape(-1).cuda(),
                        torch.load(md / "proj_mean.pt").float().reshape(1, -1).cuda(),
                        torch.load(md / "proj_std.pt").float().reshape(1, -1).cuda())
            self.bb, self.fwd = Backbone("clip_vitb16", self.g, "cuda", scfg["vit_cls"]), forward
        elif fam == "slcbm":
            import run_maps_slcbm as RS
            RS.XF.set_dataset(ds, RS.CONCEPT_SET[ds])
            deployed = yaml.safe_load((RS.XF.EXP / "config.yaml").read_text())["deployed_seed"]
            os.environ.setdefault("DCBM_CUB_DIR", "/nonexistent")
            self.art = tuple(torch.load(md / f"{n}.pt").float().cuda() for n in ("W_g", "b_g", "proj_mean", "proj_std"))
            self.m = RS.XF.load_model(deployed, "_paper")
            os.chdir(REPO)
            self.gamma, self.fwd = self.m.classifier[0].weight.float(), RS.forward
        else:
            from cbm.cfm.plan import load_cfg
            from run_maps_cfm import CFMDense, acts_logits
            self.art = tuple(torch.load(md / f"{n}.pt").float().cuda() for n in ("W_g", "b_g", "proj_mean", "proj_std"))
            self.m = CFMDense(load_cfg(REPO / "experiments" / "cfm_features" / "config.yaml")["cfm"], "cuda")
            self.fwd = acts_logits

    def maps_raw(self, xb):
        """-> (per-patch maps [b,P,K], raw [b,K], stock logits)."""
        if self.fam == "salfcbm":
            mp, c, _, lo = self.fwd(self.bb, xb, self.art, self.g, self.pool)
            return mp.permute(0, 2, 1), c, lo
        if self.fam == "slcbm":
            _, tok, a, lo = self.fwd(self.m, xb, self.art)
            return tok, a * self.art[3] + self.art[2], lo
        d, a, lo = self.fwd(self.m, xb, self.art)
        return d, a * self.art[3].reshape(1, -1) + self.art[2].reshape(1, -1), lo

    def raw(self, xb):
        return self.maps_raw(xb)[1]

    def class_maps(self, xb, yb, prms):
        mp, _, _ = self.maps_raw(xb)
        g = int(round(mp.shape[1] ** 0.5))
        out = []
        for prm in prms:
            v = eff_weight(prm, yb)
            if self.fam == "slcbm":
                v = self.gamma * v
                v = v - v.mean(1, keepdim=True)
            out.append(C.maxabs(torch.einsum("bpk,bk->bp", mp, v).reshape(len(xb), g, g)).float())
        return out


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=("dcbm", "lfcbm", "pcbm", "salfcbm", "slcbm", "cfm"))
    ap.add_argument("--dataset", default="cub")
    a = ap.parse_args()
    ds, fam = a.dataset, a.family
    M = C.meta(ds)
    ids, y = M["ids"], torch.tensor(M["y"][fam])
    P = torch.load(HERE / ds / "adapt" / f"{fam}.pt", weights_only=False)
    assert P["model_dir"] == M["model_dir"][fam]
    mdl = Global(ds, fam) if fam in ("dcbm", "lfcbm", "pcbm") else Local(ds, fam)
    outs = {m: C.out_dir(ds, f"{fam}_{m}") for m in METHODS}
    for cond in P["stats"]:
        if all((outs[m] / f"{cond}.pt").exists() for m in METHODS):
            continue
        stock = torch.load(HERE / ds / fam / "maps" / f"{cond}.pt")
        prms = [to_dev(method_params(P, m, cond)) for m in METHODS]
        arr = C.pixels(ds, cond)
        r = {m: {k: [] for k in ("pred", "prob_y", "prob_y_masked", "class_map")} for m in METHODS}
        stock_pred = []
        for s in range(0, len(ids), B):
            xb, yb = arr[s:s + B].copy(), y[s:s + B].cuda()
            raw = mdl.raw(xb)
            stock_pred.append(((raw - P["mu0"].cuda()) / P["sd0"].cuda() @ P["W"].cuda().t() + P["b"].cuda()).argmax(1).cpu())
            cms = mdl.class_maps(xb, yb, prms)
            for m, prm, cm in zip(METHODS, prms, cms):
                lo = logits_of(raw, prm)
                r[m]["pred"].append(lo.argmax(1).cpu()); r[m]["prob_y"].append(C.prob_of(lo, yb))
                r[m]["class_map"].append(cm.half().cpu())
                r[m]["prob_y_masked"].append(C.prob_of(logits_of(mdl.raw(C.masked_uint8(xb, cm)), prm), yb))
        agree = float((torch.cat(stock_pred) == stock["pred"]).float().mean())
        assert agree >= 0.995, f"{cond}: deployed-head agreement with the stock run {agree:.4f}"
        for m in METHODS:
            rr = {k: torch.cat(v) for k, v in r[m].items()}
            rr.update(maps=stock["maps"], maps_act=stock["maps_act"], contrib=stock["contrib"])
            C.save_v2(outs[m] / f"{cond}.pt", rr, ids, y, stock["concepts"], stock["concepts_act"], agree,
                      f"{M['model_dir'][fam]} + {m}")


if __name__ == "__main__":
    main()

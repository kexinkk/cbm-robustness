#!/usr/bin/env python
"""CFM native maps, RQ3 (added 2026-10-20). Runs in the CFM env, GPU.

Concept map = dense post-ReLU SAE activation per patch (14x14), which CFM max-pools into the concept
score. Class map = the head applied per patch: sum_k (w_k / sigma_k) map_k over all 8192 concepts
(w = true-class row, margin row on binary heads). AI / AD / AG: true-class probability on image and on
image x min-max class map. Gate: pooled cfm_max vs the cached CFM cells (clean only where the clean
frame matches the cached clean unit).

    python run_maps_cfm.py --dataset skincon
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
import exp_common as C  # noqa: E402
from cbm.cfm.model import CFMLaion, to_tensor_batch  # noqa: E402
from cbm.cfm.plan import load_cfg  # noqa: E402

B = 32


class CFMDense(CFMLaion):
    @torch.no_grad()
    def dense(self, x: torch.Tensor) -> torch.Tensor:
        """[B,196,8192] dense post-ReLU SAE acts per patch (pre max-pool)."""
        pooled_v = self.model.feature_extractor.get_pooled_feats(x)
        flat = pooled_v.flatten(start_dim=2).permute(0, 2, 1)
        _, _, dense = self.model.autoencoder.encode(flat, return_active=True, use_threshold=True)
        return dense


@torch.no_grad()
def acts_logits(m, arr, art):
    W, b, mu, sd = art
    d = m.dense(to_tensor_batch(arr).cuda())
    a = (d.max(1)[0] - mu) / sd
    return d, a, a @ W.t() + b


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--shown", action="store_true", help="per condition: top-k by contribution to the PREDICTED class (what the user sees), class map of the predicted class; output <family>_shown")
    ap.add_argument("--conds", default=None, help="comma-separated subset of conditions (default: all)")
    ap.add_argument("--concept-source", default=None, choices=("clean", "corrupted"), help="E11: default = config concept_source; corrupted = per-condition top-5 by contribution to the predicted class (= --shown selection) -> <family>/maps_corrupted/")
    a_ = ap.parse_args()
    corrupted = C.concept_source(a_.concept_source) == "corrupted"
    a_.shown = a_.shown or corrupted
    ds = a_.dataset
    M = C.meta(ds)
    ids, y = M["ids"], torch.tensor(M["y"]["cfm"])
    md = Path(M["model_dir"]["cfm"])
    art = tuple(torch.load(md / f"{n}.pt").float().cuda() for n in ("W_g", "b_g", "proj_mean", "proj_std"))
    W, sd = art[0], art[3].reshape(-1)
    fcfg = load_cfg(REPO / "experiments" / "cfm_features" / "config.yaml")
    m = CFMDense(fcfg["cfm"], "cuda")
    feat = Path(fcfg["out_root"]) / ds
    out = C.out_dir(ds, "cfm", "maps_corrupted") if corrupted else C.out_dir(ds, "cfm_shown" if a_.shown else "cfm")
    clean_p = C.out_dir(ds, "cfm") / "clean.pt"
    if a_.shown:
        sel_con = sel_act = None
    elif clean_p.exists():
        d0 = torch.load(clean_p)
        sel_con, sel_act = d0["concepts"], d0["concepts_act"]
    else:
        arr = C.pixels(ds, "clean")
        a0 = torch.cat([acts_logits(m, arr[s:s + B].copy(), art)[1] for s in range(0, len(ids), B)])
        sel_con, sel_act = C.select_v2(W, y.cuda(), a0)
    for cond in (a_.conds.split(",") if a_.conds else M["conditions"]):
        dst = out / f"{cond}.pt"
        if dst.exists():
            continue
        arr = C.pixels(ds, cond)
        r = {k: [] for k in ("pred", "prob_y", "prob_y_masked", "contrib", "maps", "maps_act", "class_map", "pooled")}
        sc, sa = [], []
        for s in range(0, len(ids), B):
            xb, yb = arr[s:s + B].copy(), y[s:s + B].cuda()
            d, av, lo = acts_logits(m, xb, art)
            pr = lo.argmax(1)
            wrow = C.class_weights(W, pr if a_.shown else yb)
            if a_.shown:
                ic, ia = C.topk(wrow * av).cuda(), C.topk(av).cuda()
                sc.append(ic.cpu()); sa.append(ia.cpu())
            else:
                ic, ia = sel_con[s:s + B].cuda(), sel_act[s:s + B].cuda()
            r["pred"].append(pr.cpu()); r["prob_y"].append(C.prob_of(lo, yb))
            r["pooled"].append(d.max(1)[0].cpu())
            r["contrib"].append((wrow.gather(1, ic) * av.gather(1, ic)).cpu())
            for key, idx in (("maps", ic), ("maps_act", ia)):
                mp = d.gather(2, idx[:, None, :].expand(-1, d.shape[1], -1)).permute(0, 2, 1)   # [b,k,196]
                r[key].append(C.maxabs(mp.reshape(len(xb), -1, 14, 14)))
            cm = torch.einsum("bpk,bk->bp", d, wrow / sd).reshape(len(xb), 14, 14)
            r["class_map"].append(C.maxabs(cm))
            r["prob_y_masked"].append(C.prob_of(acts_logits(m, C.masked_uint8(xb, cm), art)[2], yb))
        pooled = torch.cat(r.pop("pooled"))
        gate = None
        if not C.gate_off(ds) and (cond != "clean" or C.CFG["datasets"][ds].get("clean_crop") != "resize256_center224"):
            ref = torch.load(feat / ("clean_test.pt" if cond == "clean" else f"cells/{cond}.pt"),
                             map_location="cpu", weights_only=False)
            row = {i: j for j, i in enumerate(ref["image_ids"])}
            gate = C.cos_min(pooled, ref["cfm_max"][[row[i] for i in ids]])
            assert gate >= C.CFG["gate_min_cos"], f"{cond}: cfm_max gate failed {gate:.5f}"
        C.save_v2(dst, r, ids, y, torch.cat(sc) if a_.shown else sel_con, torch.cat(sa) if a_.shown else sel_act, gate, str(md))


if __name__ == "__main__":
    main()

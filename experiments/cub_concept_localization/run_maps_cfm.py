#!/usr/bin/env python
"""CFM native concept maps on CUB (added 2026-10-03, RQ3). Runs in the CFM env.

CFM's concept map for concept k is its dense post-ReLU SAE activation per patch,
dense[:, :, k] on the 14x14 grid (the tensor CFM max-pools into cfm_max). Same
population, conditions and concept-selection rule as run_maps.py: per image the top-k
concepts by clean contribution w[y,k] * a_std[k] to the true-class logit of the deployed
CFM head (cfm_baseline/cub/cfm/model_seed0). Output format == run_maps.py, so
compute_metrics.py runs unchanged:
    cfm/maps/<cond>.pt {ids, y, pred, concepts, contrib, maps fp16 [n,k,14,14], gate_cos_min}
Gate: pooled cfm_max of every corrupted cell vs the cached cfm_features cell (cosine).

    python run_maps_cfm.py --px $TMPDIR/px_cub
"""
from __future__ import annotations

import argparse
import json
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

from cbm.cfm.model import CFMLaion, to_tensor_batch  # noqa: E402
from cbm.cfm.plan import load_cfg  # noqa: E402
from concept_pool import select  # noqa: E402


class CFMDense(CFMLaion):
    @torch.no_grad()
    def dense(self, x: torch.Tensor) -> torch.Tensor:
        """[B,196,8192] dense post-ReLU SAE acts per patch (pre max-pool), as in __call__."""
        pooled_v = self.model.feature_extractor.get_pooled_feats(x)
        flat = pooled_v.flatten(start_dim=2).permute(0, 2, 1)
        _, _, dense = self.model.autoencoder.encode(flat, return_active=True, use_threshold=True)
        return dense


def _cond_pass(m, arr, y, sel, W, b, mu, sd, k):
    """One condition: pooled cfm_max, predictions, and (if sel given) contributions + maps."""
    pooled, preds, contribs, maps, acts = [], [], [], [], []
    for s in range(0, len(arr), 64):
        d = m.dense(to_tensor_batch(arr[s:s + 64]).cuda())                    # [b,196,8192]
        cm = d.max(1)[0]
        a = (cm - mu) / sd
        pooled.append(cm.cpu())
        preds.append((a @ W.t() + b).argmax(1).cpu())
        if sel is None:
            acts.append(a.cpu())
            continue
        idx = sel[s:s + 64].cuda()
        contribs.append((W[y[s:s + 64].cuda()].gather(1, idx) * a.gather(1, idx)).cpu())
        mp = d.gather(2, idx[:, None, :].expand(-1, d.shape[1], -1)).permute(0, 2, 1)
        mn, mx = mp.min(-1, keepdim=True).values, mp.max(-1, keepdim=True).values
        maps.append(((mp - mn) / (mx - mn).clamp_min(1e-12)).reshape(len(idx), k, 14, 14).half().cpu())
    out = {"pooled": torch.cat(pooled), "pred": torch.cat(preds)}
    if sel is None:
        out["acts"] = torch.cat(acts)
    else:
        out["contrib"], out["maps"] = torch.cat(contribs), torch.cat(maps)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--px", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    fcfg = load_cfg(REPO / "experiments" / "cfm_features" / "config.yaml")
    k = cfg["concepts_per_image"]
    px = Path(args.px)
    meta = json.loads((px / "meta.json").read_text())
    ids, y = meta["ids"], torch.tensor(meta["y"])
    md = REPO / "experiments" / "cfm_baseline" / "cub" / "cfm" / "model_seed0"
    W, b = torch.load(md / "W_g.pt").float().cuda(), torch.load(md / "b_g.pt").float().cuda()
    mu, sd = torch.load(md / "proj_mean.pt").float().cuda(), torch.load(md / "proj_std.pt").float().cuda()
    m = CFMDense(fcfg["cfm"], "cuda")
    out_dir = HERE / "cfm" / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_root = Path(fcfg["out_root"]) / "cub" / "cells"

    # fixed concept set from the clean condition (true-class contribution)
    clean_p = out_dir / "clean.pt"
    if clean_p.exists():
        sel = torch.load(clean_p)["concepts"]
    else:
        arr = np.load(px / "clean.npy")
        a = _cond_pass(m, arr, y, None, W, b, mu, sd, k)["acts"].cuda()
        sel = select(W[y.cuda()] * a, "cfm", cfg)
    for cond in meta["conditions"]:
        out = out_dir / f"{cond}.pt"
        if out.exists():
            print(f"[skip] {cond}")
            continue
        t0 = time.time()
        r = _cond_pass(m, np.load(px / f"{cond}.npy"), y, sel, W, b, mu, sd, k)
        gate = None
        if cond != "clean":
            ref = torch.load(feat_root / f"{cond}.pt", map_location="cpu", weights_only=False)
            row = {i: j for j, i in enumerate(ref["image_ids"])}
            rc = ref["cfm_max"][[row[i] for i in ids]].float()
            gate = float(F.cosine_similarity(r["pooled"].float(), rc, dim=1).min())
            assert gate >= 0.999, f"{cond}: cfm_max gate failed, min cos {gate:.5f}"
        torch.save({"ids": ids, "y": y, "pred": r["pred"], "concepts": sel, "contrib": r["contrib"],
                    "maps": r["maps"], "gate_cos_min": gate}, out)
        print(f"[cond] {cond} acc={float((r['pred'] == y).float().mean()):.4f} gate={gate} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

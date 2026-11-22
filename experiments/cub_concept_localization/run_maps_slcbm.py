#!/usr/bin/env python
"""SL-CBM native concept maps on CUB (added 2026-10-04, RQ3). Runs in the sl-cbm env.

SL-CBM's concept map for concept k is its per-patch concept saliency S_c (token_concepts,
the 1x1 projection of the CLIP patch tokens, 14x14) - the map the model pools into its
concept score. Same population, conditions and selection rule as run_maps.py (top-k concepts
by clean contribution to the true-class logit of the deployed head, family-core form:
contribution = W_g[y,k] * standardized h_k). Output format == run_maps.py.
Gate: the CLS embedding of every corrupted cell vs the cached OpenAI z (cos >= 0.9999).

    python run_maps_slcbm.py --px $TMPDIR/px_cub      (pixels from write_pixels.py)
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
sys.path.insert(0, str(REPO / "experiments" / "cub_slcbm"))
from extract_features import load_model  # noqa: E402
from concept_pool import select  # noqa: E402

TEST_Z = REPO / "experiments" / "cub_lfcbm_genericity" / "corrupted_test"


def _pass(m, arr, art, y, sel, k):
    W, b, mu, sd = art
    zs, preds, contribs, maps, acts = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, len(arr), 64):
            x = torch.from_numpy(np.ascontiguousarray(arr[s:s + 64])).permute(0, 3, 1, 2).float().div(255).cuda()
            z, _ = m.backbone.encode_image(m.normalizer(x))
            c, tok = m.encode_as_concepts(x, return_token_concepts=True)       # tok [b,196,K]
            a = (m.classifier[0](c) - mu) / sd
            zs.append(z.float().cpu())
            preds.append((a @ W.t() + b).argmax(1).cpu())
            if sel is None:
                acts.append(a.cpu())
                continue
            idx = sel[s:s + 64].cuda()
            contribs.append((W[y[s:s + 64].cuda()].gather(1, idx) * a.gather(1, idx)).cpu())
            mp = tok.gather(2, idx[:, None, :].expand(-1, tok.shape[1], -1)).permute(0, 2, 1)
            mn, mx = mp.min(-1, keepdim=True).values, mp.max(-1, keepdim=True).values
            maps.append(((mp - mn) / (mx - mn).clamp_min(1e-12)).reshape(len(idx), k, 14, 14).half().cpu())
    out = {"z": torch.cat(zs), "pred": torch.cat(preds)}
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
    k = cfg["concepts_per_image"]
    px = Path(args.px)
    meta = json.loads((px / "meta.json").read_text())
    ids, y = meta["ids"], torch.tensor(meta["y"])
    deployed = yaml.safe_load((REPO / "experiments" / "cub_slcbm" / "config.yaml").read_text())["deployed_seed"]
    md = REPO / "experiments" / "cub_slcbm" / f"model_seed{deployed}"
    art = tuple(torch.load(md / f"{n}.pt").float().cuda() for n in ("W_g", "b_g", "proj_mean", "proj_std"))
    m = load_model(deployed, "_paper")
    out_dir = HERE / "slcbm" / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_p = out_dir / "clean.pt"
    if clean_p.exists():
        sel = torch.load(clean_p)["concepts"]
    else:
        a = _pass(m, np.load(px / "clean.npy"), art, y, None, k)["acts"].cuda()
        sel = select(art[0][y.cuda()] * a, "slcbm", cfg)
    for cond in meta["conditions"]:
        out = out_dir / f"{cond}.pt"
        if out.exists():
            continue
        t0 = time.time()
        r = _pass(m, np.load(px / f"{cond}.npy"), art, y, sel, k)
        gate = None
        if cond != "clean":
            d = torch.load(TEST_Z / f"{cond}.pt", map_location="cpu", weights_only=False)
            row = {i: j for j, i in enumerate(d["image_ids"])}
            gate = float(F.cosine_similarity(r["z"], d["clip_emb"][[row[i] for i in ids]].float(), dim=1).min())
            assert gate >= 0.9999, f"{cond}: z gate failed {gate:.6f}"
        torch.save({"ids": ids, "y": y, "pred": r["pred"], "concepts": sel, "contrib": r["contrib"],
                    "maps": r["maps"], "gate_cos_min": gate}, out)
        print(f"[cond] {cond} acc={float((r['pred'] == y).float().mean()):.4f} gate={gate} ({time.time() - t0:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()

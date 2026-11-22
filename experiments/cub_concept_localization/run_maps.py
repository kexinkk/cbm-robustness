#!/usr/bin/env python
"""Concept attribution maps on CUB, clean + corrupted (added 2026-10-03, RQ3).

One SLURM array task = one corruption (all configured severities); task 0 also
runs the clean condition and writes the per-image localization GT.

Per image the concept set is FIXED from the clean condition: the top-k concepts
by contribution w[y,k] * a_std[k] to the true-class logit. Every cell then
explains those same concepts, so clean vs corrupted maps are paired.

Outputs (experiments/cub_concept_localization/<family>/maps/):
    <cond>.pt  {ids, y, pred, concepts [n,k], contrib [n,k], maps fp16 [n,k,14,14],
                gate_cos_min}                                (cond = clean | <corr>_s<sev>)
    gt.pt      {ids, keypoints [n,15,2], visible [n,15], bbox [n,4]}   (task 0)
Skip-if-exists per condition.

    PYTHONHASHSEED=0 DCBM_CUB_DIR=$TMPDIR/CUB_200_2011 \
        python run_maps.py --family dcbm --task-id 0
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from attribution.legrad_clip import LeGradCLIP, to_tensor  # noqa: E402
from corruptions.corruption_eval import _load_clip, resolve_corruptions  # noqa: E402
from corruptions.cub_corruption_eval import _build_cub_corrupt_fn, _cub_clean_image  # noqa: E402
from datasets.cub_parts import image_gt  # noqa: E402
from cbm.families import Family  # noqa: E402
from datasets.paths import cub_dir  # noqa: E402
from concept_pool import select  # noqa: E402


def concept_directions(F_: Family) -> torch.Tensor:
    """[K,512] direction in CLIP embedding space whose score each concept reads."""
    if F_.fam == "dcbm":
        return F_.art["centroids"].float()
    if F_.fam == "lfcbm":
        return F_.art["W_c"].float()            # c = W_c z: each row is a z-space direction
    if F_.fam == "pcbm":
        return F_.art["cavs"].float()           # c = <z, cav>/||cav||^2: the CAV is the direction
    raise NotImplementedError(f"directions for family {F_.fam!r} not wired yet")


def std_acts(F_: Family, z):
    return F_.core.std_acts_from_emb(z, F_.art)


def run_condition(name, pixels_fn, ids, y, sel, F_, lg, dirs, cfg, out_dir, cached_z=None):
    out = out_dir / f"{name}.pt"
    if out.exists():
        print(f"[skip] {out.name}")
        return
    dev = F_.device
    B, k = cfg["batch_images"], cfg["concepts_per_image"]
    preds, contribs, maps, coss = [], [], [], []
    t0 = time.time()
    for s in range(0, len(ids), B):
        bid = ids[s:s + B]
        x = to_tensor(pixels_fn(bid), dev)
        z = lg.encode(x)
        if cached_z is not None:
            coss.append(F.cosine_similarity(z.cpu(), cached_z[s:s + B], dim=1))
        a = std_acts(F_, z)
        logits = F_.core.logits_from_std(a, F_.art)
        idx = sel[s:s + B].to(dev)                                   # [b,k]
        W = F_.art["W_g"][y[s:s + B].to(dev)]                        # [b,K]
        contribs.append((W.gather(1, idx) * a.gather(1, idx)).cpu())
        preds.append(logits.argmax(1).cpu())
        xr = x.repeat_interleave(k, dim=0)
        m = lg.maps(xr, dirs[idx.reshape(-1)])
        maps.append(m.reshape(len(bid), k, *m.shape[1:]).half().cpu())
    gate = float(torch.cat(coss).min()) if coss else None
    if gate is not None:
        assert gate >= cfg["gate_min_cos"], f"{name}: z gate failed, min cos {gate:.6f}"
    torch.save({"ids": ids, "y": y, "pred": torch.cat(preds), "concepts": sel,
                "contrib": torch.cat(contribs), "maps": torch.cat(maps), "gate_cos_min": gate}, out)
    acc = float((torch.cat(preds) == y).float().mean())
    print(f"[cond] {name} acc={acc:.4f} gate={gate} ({time.time()-t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--task-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    args = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0", "pin PYTHONHASHSEED=0 (corruption seeds)"
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    torch.manual_seed(cfg["seed"])
    dev = "cuda"
    F_ = Family(cfg["dataset"], args.family, device=dev)
    model, _ = _load_clip(dev, "ViT-B/16")
    lg = LeGradCLIP(model, start_layer=cfg["attribution"]["start_layer"])
    dirs = concept_directions(F_).to(dev)
    out_dir = HERE / args.family / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)

    sub = torch.load(REPO / cfg["subset_source"], map_location="cpu")
    ids = list(sub["image_ids"])
    te_ids, _, y_all = F_.clean("test")
    row = {i: r for r, i in enumerate(te_ids)}
    y = y_all[[row[i] for i in ids]]
    _, _, _, classes = F_.core.load_emb_split("cub", "test")
    cls_by_id = {i: classes[int(y_all[row[i]])] for i in ids}

    clean_px = lambda b: np.stack([_cub_clean_image(i, cls_by_id[i]) for i in b])
    # fixed concept set from the clean condition (true-class contribution)
    with torch.no_grad():
        zc = torch.cat([lg.encode(to_tensor(clean_px(ids[s:s + 64]), dev)) for s in range(0, len(ids), 64)])
        a = std_acts(F_, zc)
        contrib = F_.art["W_g"][y.to(dev)] * a
        sel = select(contrib, args.family, cfg)

    if args.task_id == 0:
        run_condition("clean", clean_px, ids, y, sel, F_, lg, dirs, cfg, out_dir)
        gt_p = out_dir / "gt.pt"
        if not gt_p.exists():
            gts = []
            for i in ids:
                with Image.open(cub_dir() / "images" / cls_by_id[i] / i) as im:
                    gts.append(image_gt(i, *im.size))
            torch.save({"ids": ids, "keypoints": torch.tensor(np.stack([g["keypoints"] for g in gts])),
                        "visible": torch.tensor(np.stack([g["visible"] for g in gts])),
                        "bbox": torch.tensor(np.stack([g["bbox"] for g in gts]))}, gt_p)
            print(f"[gt] {gt_p}", flush=True)

    corr = resolve_corruptions(cfg["corruption_set"])[args.task_id]
    corrupt = _build_cub_corrupt_fn(cls_by_id)
    full_src = F_.cfg["eval"]["full_source"]["cub"]
    for sev in cfg["severities"]:
        cell = torch.load(REPO / full_src.format(corr=corr, sev=sev), map_location="cpu")
        crow = {i: r for r, i in enumerate(cell["image_ids"])}
        cz = cell["clip_emb"][[crow[i] for i in ids]].float()
        run_condition(f"{corr}_s{sev}", lambda b, c=corr, s=sev: corrupt(b, c, s),
                      ids, y, sel, F_, lg, dirs, cfg, out_dir, cached_z=cz)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Localization metrics from saved maps (added 2026-10-03, RQ3). CPU.

Per condition (clean + every cell present in <family>/maps/):
  concept level  pointing / inclusion vs the concept's part-group keypoints
                 (part-labelled concepts only), bbox energy / bbox point (all),
                 spearman + top-20% IoU vs the clean map of the same concept
  class level    evidence map = sum_j relu(contrib_j) * map_j over the image's
                 fixed concepts; bbox energy / bbox point
  2x2            {prediction right, wrong} x {class evidence argmax on, off the bird}
  part 2x2       (2026-10-20, RQ2 plan v2) {right, wrong} x {part pointing hit, miss} over
                 part-labelled (image, concept) pairs; rfwr_part = right_miss / right
  baselines      centred Gaussian for pointing, inclusion, bbox point, bbox energy and
                 rfwr_part; uniform map for bbox energy
  main metrics   (2026-10-20, after the six-family run) pointing_gain_right = pointing gain over
                 the centre on correctly predicted images; evidence_top20_in_bbox = share of the
                 class-evidence map's top-20 % area inside the bbox (contrast-free, unlike energy)
Writes <family>/localization.json (per condition + per-severity means).

    python compute_metrics.py --family dcbm
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from attribution import localization as L  # noqa: E402
from datasets.cub_parts import PARTS  # noqa: E402

PART_GROUP = {"beak": "head", "crown": "head", "forehead": "head", "left eye": "head",
              "right eye": "head", "nape": "head", "throat": "head",
              "left wing": "wing", "right wing": "wing", "tail": "tail",
              "left leg": "leg", "right leg": "leg",
              "back": "body", "belly": "body", "breast": "body"}
def _group_idx(labels: dict) -> dict:
    """Keypoint index tensor for every part label in use ('+'-joined labels = union)."""
    from datasets.cub_parts import group_part_indices
    used = {v["label"] for v in labels.values()} - {"object", "none"}
    return {g: torch.tensor(group_part_indices(g, PART_GROUP)) for g in used}


def nanmean(x: torch.Tensor) -> float | None:
    x = x[~torch.isnan(x)]
    return float(x.mean()) if len(x) else None


def top_area_in_box(u: torch.Tensor, box_m: torch.Tensor, q: float = 0.2) -> torch.Tensor:
    """[n,H,W] -> [n] share of the map's top-q area that lies inside the box."""
    flat = u.flatten(1)
    thr = flat.topk(max(1, int(q * flat.shape[1])), dim=1).values[:, -1:]
    top = flat >= thr
    return (top & box_m.flatten(1)).sum(1).float() / top.sum(1).float()


def condition_metrics(d, clean, gt, labels) -> dict:
    GROUP_IDX = _group_idx(labels)
    n, k = d["concepts"].shape
    u = L.upsample(d["maps"].float())                                     # [n,k,224,224]
    box = L.bbox_mask(gt["bbox"])                                          # [n,224,224]
    radius = (0.1 * ((gt["bbox"][:, 2] - gt["bbox"][:, 0]) * (gt["bbox"][:, 3] - gt["bbox"][:, 1])).sqrt()
              ).clamp_min(15.0)
    point, incl = torch.full((n, k), float("nan")), torch.full((n, k), float("nan"))
    for j in range(k):
        lab = [labels[f"concept_{int(c)}"]["label"] for c in d["concepts"][:, j]]
        for g, pidx in GROUP_IDX.items():
            rows = torch.tensor([i for i, l in enumerate(lab) if l == g], dtype=torch.long)
            if len(rows) == 0:
                continue
            pts, vis = gt["keypoints"][rows][:, pidx], gt["visible"][rows][:, pidx]
            point[rows, j] = L.pointing(u[rows, j], pts, vis, radius[rows])
            incl[rows, j] = L.inclusion(u[rows, j], pts, vis)
    be = torch.stack([L.bbox_energy(u[:, j], box) for j in range(k)], 1)
    bp = torch.stack([L.bbox_point(u[:, j], box) for j in range(k)], 1)
    w = d["contrib"].float().clamp_min(0)
    ev = (w[:, :, None, None] * u).sum(1)
    ev_bp = L.bbox_point(ev, box)
    correct = (d["pred"] == d["y"]).float()
    # reference maps: a centred Gaussian (center-bias baseline) and a uniform map
    yy, xx = torch.meshgrid(torch.arange(L.SIZE).float(), torch.arange(L.SIZE).float(), indexing="ij")
    cen = torch.exp(-((xx - L.SIZE / 2) ** 2 + (yy - L.SIZE / 2) ** 2) / (2 * (L.SIZE / 4) ** 2))
    cen = cen.expand(n, L.SIZE, L.SIZE)
    point_cen, incl_cen = torch.full((n, k), float("nan")), torch.full((n, k), float("nan"))
    for j in range(k):
        lab = [labels[f"concept_{int(c)}"]["label"] for c in d["concepts"][:, j]]
        for g, pidx in GROUP_IDX.items():
            rows = torch.tensor([i for i, l in enumerate(lab) if l == g], dtype=torch.long)
            if len(rows):
                pts, vis = gt["keypoints"][rows][:, pidx], gt["visible"][rows][:, pidx]
                point_cen[rows, j] = L.pointing(cen[rows], pts, vis, radius[rows])
                incl_cen[rows, j] = L.inclusion(cen[rows], pts, vis)

    def part_2x2(hit):
        """Shares over part-labelled pairs of {right, wrong} x {hit, miss}; rfwr = miss | right."""
        ok = ~torch.isnan(hit)
        r, h = correct[:, None].expand(n, k)[ok], hit[ok]
        if not len(h):
            return {}
        rh, rm = float((r * h).mean()), float((r * (1 - h)).mean())
        return {"right_hit": rh, "right_miss": rm, "wrong_hit": float(((1 - r) * h).mean()),
                "wrong_miss": float(((1 - r) * (1 - h)).mean()), "rfwr_part": rm / max(rh + rm, 1e-12)}

    p2, p2_cen = part_2x2(point), part_2x2(point_cen)
    rk = correct.bool()[:, None].expand(n, k)
    out = {"acc": float(correct.mean()),
           "baseline_center_pointing": nanmean(point_cen),
           "baseline_center_inclusion": nanmean(incl_cen),
           "baseline_center_bbox_point": float(L.bbox_point(cen, box).mean()),
           "baseline_center_bbox_energy": float(L.bbox_energy(cen, box).mean()),
           "baseline_uniform_bbox_energy": float(box.flatten(1).float().mean(1).mean()),
           "concept_pointing": nanmean(point), "concept_inclusion": nanmean(incl),
           "pointing_gain": nanmean(point) - nanmean(point_cen) if p2 else None,
           "pointing_gain_right": (nanmean(point[rk]) - nanmean(point_cen[rk])
                                   if p2 and nanmean(point[rk]) is not None else None),
           "evidence_top20_in_bbox": float(top_area_in_box(ev, box).mean()),
           "baseline_center_top20_in_bbox": float(top_area_in_box(cen, box).mean()),
           **{f"part_{key}": v for key, v in p2.items()},
           "baseline_center_rfwr_part": p2_cen.get("rfwr_part"),
           "n_part_concepts": int((~torch.isnan(point)).sum()),
           "concept_bbox_energy": float(be.mean()), "concept_bbox_point": float(bp.mean()),
           "evidence_bbox_energy": float(L.bbox_energy(ev, box).mean()),
           "evidence_bbox_point": float(ev_bp.mean()),
           "right_on": float((correct * ev_bp).mean()), "right_off": float((correct * (1 - ev_bp)).mean()),
           "wrong_on": float(((1 - correct) * ev_bp).mean()), "wrong_off": float(((1 - correct) * (1 - ev_bp)).mean())}
    if clean is not None:
        a, b = clean["maps"].float().flatten(2), d["maps"].float().flatten(2)
        out["map_spearman_vs_clean"] = float(L.spearman(a.reshape(n * k, -1), b.reshape(n * k, -1)).mean())
        out["map_top20_iou_vs_clean"] = float(L.top_iou(a.reshape(n * k, -1), b.reshape(n * k, -1)).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    args = ap.parse_args()
    root = HERE / args.family
    gt = torch.load(root / "maps" / "gt.pt")
    labels = json.loads((root / "concept_parts.json").read_text())["concepts"]
    clean = torch.load(root / "maps" / "clean.pt")
    assert list(clean["ids"]) == list(gt["ids"])
    res = {"clean": condition_metrics(clean, None, gt, labels)}
    for p in sorted((root / "maps").glob("*_s[0-9].pt")):
        d = torch.load(p)
        assert list(d["ids"]) == list(gt["ids"]) and torch.equal(d["concepts"], clean["concepts"])
        res[p.stem] = condition_metrics(d, clean, gt, labels)
        print(f"[metrics] {p.stem} acc={res[p.stem]['acc']:.3f} "
              f"point={res[p.stem]['concept_pointing']} ev_on={res[p.stem]['evidence_bbox_point']:.3f}", flush=True)
    by_sev = {}
    for key, v in res.items():
        if key == "clean":
            continue
        by_sev.setdefault(key.rsplit("_s", 1)[1], []).append(v)
    sev_mean = {s: {m: float(np.mean([x[m] for x in vs if x[m] is not None and not
                                      (isinstance(x[m], float) and math.isnan(x[m]))]))
                    for m in vs[0] if isinstance(vs[0][m], (int, float))}
                for s, vs in sorted(by_sev.items())}
    (root / "localization.json").write_text(json.dumps({"family": args.family, "clean": res["clean"],
                                                         "per_severity_mean": sev_mean, "cells": res},
                                                        indent=1))
    print(json.dumps({"clean": res["clean"], "per_severity_mean": sev_mean}, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Data-driven concept -> CUB part-group mapping for DCBM (added 2026-10-03, RQ3).

DCBM concepts are K-means centroids of SAM2 crops from clean train images, so a
concept's location is where its member crops sit:
  1. each segcrop embedding is assigned to its nearest centroid (cosine);
  2. each crop's box (SAM2 stats, original pixels: CUB images are < 1024 px so
     upstream resize_image is the identity) is labelled with the part groups whose
     VISIBLE keypoints fall inside it;
  3. a crop touching >= `max_groups_part` groups is an object-level crop, one with
     no keypoint is background;
  4. concept label = the part group present in >= `vote_share` of its member crops
     (part-level crops only), else "object" (mostly object-level crops) or "none".

Output: <family>/concept_parts.json  {concept_k: {label, share, n_crops, n_part, n_object, n_none}}
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from datasets.cub_parts import PARTS, _tables  # noqa: E402
from cbm.families import Family  # noqa: E402

PART_GROUP = {"beak": "head", "crown": "head", "forehead": "head", "left eye": "head",
              "right eye": "head", "nape": "head", "throat": "head",
              "left wing": "wing", "right wing": "wing", "tail": "tail",
              "left leg": "leg", "right leg": "leg",
              "back": "body", "belly": "body", "breast": "body"}

SEG = Path.home() / "DCBM" / "data" / "Segments"


def text_family(fam: str) -> None:
    """Text-named families: keyword rules on the concept phrase (cub_parts.text_concept_group)."""
    from datasets.cub_parts import text_concept_group
    F_ = Family("cub", fam)
    if fam == "slcbm":  # Koh's 112 CUB attributes (same order as the head), exact part names
        import json as _j
        from datasets.paths import DATA_DIR
        names = _j.loads((DATA_DIR / "checkpoints" / "slcbm" / "cub_processed" / "attributes.json").read_text())["attributes"]
    elif fam == "cfm":   # SAE concepts are CLIP-text named in the released checkpoint
        from cbm.cfm.plan import load_cfg
        ck = Path(load_cfg(HERE.parents[0] / "cfm_features" / "config.yaml")["cfm"]["ckpt_dir"])
        names = (ck / "SAE" / "concept_names.txt").read_text().split("\n")[:F_.art["W_g"].shape[1]]
    elif fam == "salfcbm":  # LF-CBM CUB list, all 370 kept (2026-10-20); LF-CBM's 329 are a subset
        names = [c for c in (F_.model_dir / "concepts.txt").read_text().split("\n") if c.strip()]
        assert len(names) == F_.art["W_g"].shape[1], len(names)
    else:
        names = [c for c in F_.art["concepts"] if c.strip()]
        assert len(names) == F_.art["W_c" if "W_c" in F_.art else "cavs"].shape[0], len(names)
    out = {f"concept_{k}": {"label": text_concept_group(n), "name": n} for k, n in enumerate(names)}
    dst = HERE / fam / "concept_parts.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({"rule": "keyword (cub_parts.TEXT_GROUP_KEYWORDS)", "concepts": out}, indent=1))
    print("labels:", Counter(v["label"] for v in out.values()).most_common())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="dcbm")
    ap.add_argument("--vote-share", type=float, default=0.5)
    ap.add_argument("--max-groups-part", type=int, default=3)
    args = ap.parse_args()
    if args.family != "dcbm":
        return text_family(args.family)
    F_ = Family("cub", "dcbm")
    C = F.normalize(F_.art["centroids"].float(), dim=1)

    stats = {}
    for p in sorted(glob.glob(str(SEG / "stats" / "CUB_200_2011_SAM2_STATS_shard*of4.torch"))):
        stats.update({k: v for k, v in torch.load(p, weights_only=False).items()
                      if not str(k).startswith("total")})
    seg = torch.load(SEG / "segcrop_CUB_200_2011_SAM2_CLIP-ViT-B16.torch", weights_only=False)
    names = list(seg)
    E = F.normalize(torch.stack([seg[n][0].float() for n in names]), dim=1)
    assign = (E @ C.t()).argmax(1).numpy()

    _, file_to_idx, locs, _ = _tables()
    crop_label = []
    for n in names:
        stem, i = n.split("_OUT_CROP_")[0], int(n.split("_OUT_CROP_")[1].split("_")[0])
        x, y, w, h = stats[stem]["segments"][i]
        kp = locs[file_to_idx[stem + ".jpg"]]
        inside = (kp[:, 2] > 0) & (kp[:, 0] >= x) & (kp[:, 0] <= x + w) & (kp[:, 1] >= y) & (kp[:, 1] <= y + h)
        groups = {PART_GROUP[PARTS[j]] for j in np.flatnonzero(inside)}
        crop_label.append("none" if not groups else ("object" if len(groups) >= args.max_groups_part
                                                      else tuple(sorted(groups))))
    out = {}
    for k in range(C.shape[0]):
        mem = [crop_label[j] for j in np.flatnonzero(assign == k)]
        part = [g for lab in mem if isinstance(lab, tuple) for g in lab]
        n_part = sum(isinstance(l, tuple) for l in mem)
        n_obj, n_none = mem.count("object"), mem.count("none")
        label, share = "none", 0.0
        if mem:
            top = Counter(part).most_common(1)
            if top and n_part >= max(n_obj, n_none) and top[0][1] / max(n_part, 1) >= args.vote_share:
                label, share = top[0][0], top[0][1] / n_part
            elif n_obj >= n_none:
                label, share = "object", n_obj / len(mem)
            else:
                share = n_none / len(mem)
        out[f"concept_{k}"] = {"label": label, "share": round(share, 3), "n_crops": len(mem),
                               "n_part": n_part, "n_object": n_obj, "n_none": n_none}
    dst = HERE / "dcbm" / "concept_parts.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({"rule": vars(args), "concepts": out}, indent=1))
    print("labels:", Counter(v["label"] for v in out.values()).most_common())


if __name__ == "__main__":
    main()

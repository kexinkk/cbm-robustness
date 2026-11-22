#!/usr/bin/env python
"""SAM2 pseudo-lesion masks for the RQ2 skin populations (added 2026-10-30). GPU, a few minutes.

Population + frame = data/concept_localization_px/<ds>/clean.npy (224x224, Resize(256)+CenterCrop(224)),
so masks align with the saved RQ2 maps. SAM2.1 hiera-large, two prompts per image:
  point  centre (112, 112), foreground label
  box    central 60 % of the frame [22.4, 22.4, 201.6, 201.6]
multimask_output=True for both (3 candidates each); keep the candidate with the highest predicted IoU
over all 6. Writes <ds>/masks.pt {ids, mask [n,224,224] bool, frac, pred_iou, prompt (0 point / 1 box),
cand_iou [n,2,3]}. Skip-if-exists.

    python sam2_masks.py --dataset skincon
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"   # dot, not underscore (gotcha #4)
SAM2_CKPT = Path.home() / "DCBM/data/Segments/scripts/utilities/segment_anything_2/checkpoints/sam2.1_hiera_large.pt"
PROMPTS = ["point", "box"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["skincon", "derm7pt"])
    a = ap.parse_args()
    out = HERE / a.dataset / "masks.pt"
    if out.exists():
        print(f"[sam2] {out} exists, skipping")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    px_dir = REPO / "data" / "concept_localization_px" / a.dataset
    ids = json.loads((px_dir / "meta.json").read_text())["ids"]
    px = np.load(px_dir / "clean.npy", mmap_mode="r")
    assert px.shape == (len(ids), 224, 224, 3), px.shape

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    torch.manual_seed(0)
    model = build_sam2(SAM2_CONFIG, str(SAM2_CKPT), device="cuda")
    pred = SAM2ImagePredictor(model)
    pt, lab = np.array([[112.0, 112.0]]), np.array([1])
    box = np.array([0.2 * 224, 0.2 * 224, 0.8 * 224, 0.8 * 224])

    n = len(ids)
    mask = np.zeros((n, 224, 224), bool)
    cand_iou = np.zeros((n, 2, 3), np.float32)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(n):
            pred.set_image(np.ascontiguousarray(px[i]))
            m0, s0, _ = pred.predict(point_coords=pt, point_labels=lab, multimask_output=True)
            m1, s1, _ = pred.predict(box=box, multimask_output=True)
            ms, ss = np.concatenate([m0, m1]), np.concatenate([s0, s1])
            cand_iou[i] = ss.reshape(2, 3)
            mask[i] = ms[int(ss.argmax())] > 0.5
            if i % 100 == 0:
                print(f"[sam2] {a.dataset} {i}/{n}", flush=True)
    best = cand_iou.reshape(n, 6).argmax(1)
    torch.save({"ids": ids, "mask": torch.from_numpy(mask), "frac": torch.from_numpy(mask.mean((1, 2))),
                "pred_iou": torch.from_numpy(cand_iou.reshape(n, 6).max(1)), "prompt": torch.from_numpy(best // 3),
                "cand_iou": torch.from_numpy(cand_iou), "prompts": PROMPTS, "sam2_ckpt": str(SAM2_CKPT),
                "frame": "resize256_center224 (RQ2 px)"}, out)
    print(f"[sam2] wrote {out} n={n} mean frac={mask.mean():.3f} box wins={(best // 3).mean():.3f}")


if __name__ == "__main__":
    main()

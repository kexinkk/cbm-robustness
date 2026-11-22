#!/usr/bin/env python
"""Pseudo-lesion masks -> RQ2 gt.pt + contact sheets + masks_summary.md (added 2026-10-30). CPU, seconds.

Flags: lesion fraction > FRAC_HI (close-up, lesion fills the frame, mask uninformative) or < FRAC_LO.
Flagged images are excluded through the compute_metrics `ok` convention (ok = obj_mask.any()): their
obj_mask is zeroed; the raw SAM2 mask stays in `obj_mask_raw`, the flag in `ok`.
Writes experiments/concept_localization/<ds>/gt.pt (+ own copy <ds>/gt.pt), figures/<ds>_contact.png.

    python write_gt.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FRAC_HI, FRAC_LO = 0.9, 0.02
DATASETS = ["skincon", "derm7pt"]


def contact_sheet(ds: str, m: dict, ok: np.ndarray) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    px = np.load(REPO / "data" / "concept_localization_px" / ds / "clean.npy", mmap_mode="r")
    idx = np.sort(np.random.default_rng(0).choice(len(m["ids"]), 24, replace=False))
    fig, axs = plt.subplots(4, 6, figsize=(15, 10.5))
    for ax, i in zip(axs.flat, idx):
        mk = m["mask"][i].numpy()
        ov = px[i].astype(float) / 255
        ov[mk] = 0.6 * ov[mk] + 0.4 * np.array([0.0, 1.0, 0.0])
        ax.imshow(ov)
        ax.contour(mk.astype(float), levels=[0.5], colors="lime", linewidths=0.8)
        ax.set_title(f"{i}: f={float(m['frac'][i]):.2f} iou={float(m['pred_iou'][i]):.2f} "
                     f"{m['prompts'][int(m['prompt'][i])]}{'' if ok[i] else ' FLAG'}", fontsize=7)
        ax.axis("off")
    fig.suptitle(f"{ds}: SAM2 pseudo-lesion masks (24 random, seed 0)")
    fig.tight_layout()
    p = HERE / "figures" / f"{ds}_contact.png"
    p.parent.mkdir(exist_ok=True)
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def main() -> None:
    lines = ["# SAM2 pseudo-lesion masks (skin_lesion_grounding, 2026-10-30)", "",
             "SAM2.1 hiera-large on the RQ2 clean pixels (224, Resize(256)+CenterCrop(224)); prompts = centre point "
             "and central-60 % box, 3 candidates each, highest predicted IoU kept. "
             f"Flags: fraction > {FRAC_HI} (lesion fills frame) or < {FRAC_LO}; flagged images are excluded "
             "(obj_mask zeroed, so compute_metrics `ok` drops them). Reference = pseudo-lesion mask, not ground truth.", "",
             "| dataset | n | frac q10 | q25 | median | q75 | q90 | mean | > 0.9 | < 0.02 | kept | box wins | point wins | pred IoU median |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        m = torch.load(HERE / ds / "masks.pt")
        f = m["frac"].numpy()
        hi, lo = f > FRAC_HI, f < FRAC_LO
        ok = ~(hi | lo)
        raw = m["mask"].bool()
        obj = raw.clone()
        obj[torch.from_numpy(~ok)] = False
        gt = {"ids": list(m["ids"]), "obj_mask": obj, "obj_mask_raw": raw, "ok": torch.from_numpy(ok),
              "prior": raw[torch.from_numpy(ok)].float().mean(0), "frac": m["frac"], "pred_iou": m["pred_iou"],
              "prompt": m["prompt"], "flag_hi": torch.from_numpy(hi), "flag_lo": torch.from_numpy(lo),
              "source": "SAM2 pseudo-lesion mask (experiments/skin_lesion_grounding, 2026-10-30)"}
        own = HERE / ds / "gt.pt"
        torch.save(gt, own)
        dst = REPO / "experiments" / "concept_localization" / ds / "gt.pt"
        shutil.copyfile(own, dst)
        contact_sheet(ds, m, ok)
        q = np.quantile(f, [0.1, 0.25, 0.5, 0.75, 0.9])
        box = int((m["prompt"] == 1).sum())
        lines.append(f"| {ds} | {len(f)} | " + " | ".join(f"{v:.3f}" for v in q) + f" | {f.mean():.3f} | {int(hi.sum())} | "
                     f"{int(lo.sum())} | {int(ok.sum())} ({ok.mean():.1%}) | {box} | {len(f) - box} | "
                     f"{float(m['pred_iou'].median()):.3f} |")
        print(f"[gt] {ds}: kept {int(ok.sum())}/{len(f)}, hi {int(hi.sum())}, lo {int(lo.sum())} -> {dst}")
    lines += ["", "Contact sheets: `figures/<ds>_contact.png` (green = mask, FLAG = excluded).", ""]
    (HERE / "masks_summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()

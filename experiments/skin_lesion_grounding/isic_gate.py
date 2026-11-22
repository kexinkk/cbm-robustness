#!/usr/bin/env python
"""ISIC-2017 domain-shift gate for the Derm7pt global models (added 2026-10-30). GPU, a few minutes.

Embeds the 600 ISIC-2017 test images exactly as the Derm7pt test cells (derm7pt.data.clean_image:
Resize(256)+CenterCrop(224) -> CLIP ViT-B/16 preprocess -> encode_image), scores the deployed dcbm / lfcbm /
pcbm heads (Family("derm7pt", fam).logits), AUROC melanoma vs rest = roc_auc(y_mel, logit_mel - logit_other)
(failure_analysis convention, melanoma = class 0). Reference: Derm7pt clean test AUROC, recomputed from
Family.clean("test") and read from derm7pt_failure_analysis/<fam>/output.json.
Gate: pass iff AUROC_ISIC - 0.5 >= 0.8 * (AUROC_Derm7pt - 0.5). Writes isic/clean_z.pt (skip-if-exists),
isic/gate.json, isic_gate.md. Localization on ISIC is out of scope.

    python isic_gate.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from sklearn.metrics import roc_auc_score  # noqa: E402

ISIC = REPO / "data" / "raw" / "isic2017"
IMG_DIR = ISIC / "extracted" / "ISIC-2017_Test_v2_Data"
FAMS = ["dcbm", "lfcbm", "pcbm"]


def embed_raw(ids: list[str]) -> torch.Tensor:
    """Secondary: CLIP preprocess straight on the full image (= how the clean Derm7pt split files were built)."""
    out = HERE / "isic" / "clean_z_rawpreprocess.pt"
    if out.exists():
        return torch.load(out)["clip_emb"]
    from PIL import Image
    from corruptions.corruption_eval import _load_clip
    model, preprocess = _load_clip("cuda", clip_arch="ViT-B/16")
    zs = []
    with torch.no_grad():
        for s in range(0, len(ids), 64):
            b = []
            for i in ids[s:s + 64]:
                with Image.open(IMG_DIR / f"{i}.jpg") as im:
                    b.append(preprocess(im.convert("RGB")))
            zs.append(model.encode_image(torch.stack(b).cuda()).float().cpu())
    z = torch.cat(zs)
    torch.save({"clip_emb": z, "image_ids": ids, "pipeline": "CLIP ViT-B/16 preprocess on full image"}, out)
    return z


def embed(ids: list[str]) -> torch.Tensor:
    out = HERE / "isic" / "clean_z.pt"
    if out.exists():
        d = torch.load(out)
        assert d["image_ids"] == ids
        return d["clip_emb"]
    from corruptions.corruption_eval import _clip_forward_factory, _load_clip
    from datasets.derm7pt.data import clean_image
    from common.seeding import set_all_seeds
    set_all_seeds(42)
    model, preprocess = _load_clip("cuda", clip_arch="ViT-B/16")
    fwd = _clip_forward_factory(model, preprocess, "cuda")
    zs = []
    for s in range(0, len(ids), 64):
        zs.append(fwd(np.stack([clean_image(IMG_DIR / f"{i}.jpg") for i in ids[s:s + 64]])))
        print(f"[isic] embedded {s + len(zs[-1])}/{len(ids)}", flush=True)
    z = torch.cat(zs).float()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"clip_emb": z, "image_ids": ids, "pipeline": "derm7pt.data.clean_image + CLIP ViT-B/16 preprocess"}, out)
    return z


def auroc(logits: torch.Tensor, is_mel: np.ndarray) -> float:
    return float(roc_auc_score(is_mel, (logits[:, 0] - logits[:, 1]).cpu().numpy()))


def main() -> None:
    from cbm.families import Family
    rows = list(csv.DictReader(open(ISIC / "ISIC-2017_Test_v2_Part3_GroundTruth.csv")))
    ids = [r["image_id"] for r in rows]
    y_mel = np.array([float(r["melanoma"]) > 0.5 for r in rows])
    z = embed(ids)
    z_raw = embed_raw(ids)
    res = {"n": len(ids), "n_melanoma": int(y_mel.sum()), "models": {}}
    for fam in FAMS:
        F = Family("derm7pt", fam)
        with torch.no_grad():
            a_isic = auroc(F.logits(z), y_mel)
            a_isic_raw = auroc(F.logits(z_raw), y_mel)
            tid, tz, ty = F.clean("test")
            a_d7 = auroc(F.logits(tz), (torch.as_tensor(ty) == 0).numpy())
        ref = json.loads((REPO / "experiments" / "derm7pt_failure_analysis" / fam / "output.json").read_text())["cells"]["clean"]["auc"]  # clean cell AUROC (clean_reference is a note string)
        thr = 0.5 + 0.8 * (ref - 0.5)
        res["models"][fam] = {"auroc_isic": a_isic, "auroc_isic_rawpreprocess": a_isic_raw, "auroc_derm7pt_ref": ref, "auroc_derm7pt_recomputed": a_d7,
                              "threshold": thr, "pass": bool(a_isic - 0.5 >= 0.8 * (ref - 0.5)), "model_dir": str(F.model_dir)}
        print(f"[gate] {fam}: ISIC {a_isic:.3f}  Derm7pt {ref:.3f} (recomputed {a_d7:.3f})  thr {thr:.3f}", flush=True)
    (HERE / "isic" / "gate.json").write_text(json.dumps(res, indent=1))
    L = ["# ISIC-2017 gate: Derm7pt global models on ISIC-2017 test (clean, 2026-10-30)", "",
         f"ISIC-2017 test n = {res['n']} ({res['n_melanoma']} melanoma); embedded as the Derm7pt test cells "
         "(Resize(256)+CenterCrop(224), CLIP ViT-B/16). AUROC melanoma vs rest. "
         "Gate: AUROC_ISIC - 0.5 >= 0.8 x (AUROC_Derm7pt - 0.5).", "",
         "| model | AUROC ISIC | AUROC Derm7pt (tab:models) | recomputed | threshold | gate | ISIC, full-image preprocess (secondary) |", "|---|---|---|---|---|---|---|"]
    for fam, m in res["models"].items():
        L.append(f"| {fam} | {m['auroc_isic']:.3f} | {m['auroc_derm7pt_ref']:.3f} | {m['auroc_derm7pt_recomputed']:.3f} | "
                 f"{m['threshold']:.3f} | {'pass' if m['pass'] else 'fail'} | {m['auroc_isic_rawpreprocess']:.3f} |")
    L += ["", "No ISIC localization was run; the author decides whether (a) proceeds.", ""]
    (HERE / "isic_gate.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()

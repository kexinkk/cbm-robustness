#!/usr/bin/env python
"""SALF-CBM checkpoint-equivalence check (added 2026-10-03).

Validates our paper-based implementation (cbm.salfcbm.model) against the
authors' released inference code (~/show-and-tell/cbm.py) and ImageNet ResNet-50 checkpoint.

(a) exact: our model with the released code's settings (12x12 map, softmax pooling) vs the
    official CBM_model on the same images -> max |logit diff|, prediction agreement.
(b) forensic: the released proj_mean/proj_std were computed at training time from pooled
    concept activations. Recompute them on ImageNet train images for map_size in {7x7 (paper),
    12x12 (code)} x pooling in {avg, max, softmax}; the variant whose statistics match
    identifies how the checkpoint was trained.
(c) top-1 of every variant (released head) on a class-stratified ImageNet test subset.

Images: DCBM_IMAGENET_DIR staged from imagenet_test.tar + imagenet_subset.tar.
Writes summary.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OFFICIAL = Path(os.environ.get("SALFCBM_REPO", Path.home() / "show-and-tell"))  # github.com/itaybenou/show-and-tell
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(OFFICIAL))
from cbm.cfm.pixels import train_fit_listing  # noqa: E402
from cbm.dcbm.core import load_emb_split  # noqa: E402
from datasets.paths import imagenet_image_path  # noqa: E402
from cbm.salfcbm.model import SALFCBM  # noqa: E402

N_TEST_PER_CLASS, N_TRAIN_PER_CLASS, BS = 10, 5, 100
VARIANTS = [((m, m), p) for m in (7, 12) for p in ("avg", "max", "softmax")]


def stratified(ids, labels, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for c in sorted(set(labels)):
        idx = [i for i, l in enumerate(labels) if l == c]
        out += [idx[j] for j in torch.randperm(len(idx), generator=g)[:k].tolist()]
    return [ids[i] for i in out], [labels[i] for i in out]


def main() -> None:
    import cbm as official_cbm
    import data_utils
    dev = "cuda"
    ck = OFFICIAL / "salf-cbm_models" / "imagenet"
    off = official_cbm.load_cbm(str(ck), "resnet50_imagenet", dev).eval()
    pre = data_utils.get_resnet_imagenet_preprocess()
    W = {k: torch.load(ck / f"{k}.pt", map_location=dev) for k in ("W_c", "W_g", "b_g", "proj_mean", "proj_std")}
    backbone = off.backbone

    def feats(split, ids, wnids):
        for s in range(0, len(ids), BS):
            x = torch.stack([pre(Image.open(imagenet_image_path(split, w, i)).convert("RGB"))
                             for i, w in zip(ids[s:s + BS], wnids[s:s + BS])]).to(dev)
            with torch.no_grad():
                yield x, backbone(x).last_hidden_state

    te_ids, _, te_y, classes = load_emb_split("imagenet", "test")
    te_w = [classes[int(c)] for c in te_y]
    ids, wn = stratified(list(te_ids), te_w, N_TEST_PER_CLASS)
    y = torch.tensor([classes.index(w) for w in wn])
    models = {f"{m[0]}x{m[1]}_{p}": SALFCBM(W["W_c"], W["W_g"], W["b_g"], W["proj_mean"], W["proj_std"],
                                             map_size=m, pooling=p).to(dev) for m, p in VARIANTS}
    preds = {k: [] for k in models}
    off_pred, maxdiff = [], 0.0
    for x, f in feats("test", ids, wn):
        with torch.no_grad():
            lo = off(x)[0]
            off_pred.append(lo.argmax(1).cpu())
            for k, m in models.items():
                lg = m(f)["logits"]
                preds[k].append(lg.argmax(1).cpu())
                if k == "12x12_softmax":
                    maxdiff = max(maxdiff, float((lg - lo).abs().max()))
    off_pred = torch.cat(off_pred)
    acc = {k: float((torch.cat(v) == y).float().mean()) for k, v in preds.items()}
    agree = float((torch.cat(preds["12x12_softmax"]) == off_pred).float().mean())
    res = {"n_test": len(ids), "official_top1": float((off_pred == y).float().mean()),
           "exact_check": {"variant": "12x12_softmax", "max_abs_logit_diff": maxdiff, "pred_agreement": agree},
           "top1_by_variant": acc}
    print(json.dumps(res, indent=1), flush=True)

    tr_ids, tr_cls = train_fit_listing("imagenet", {"emb_name": "ImageNet"})
    t_ids, t_w = stratified(tr_ids, tr_cls, N_TRAIN_PER_CLASS)
    sums = {k: [0.0, 0.0, 0] for k in models}
    for _, f in feats("train", t_ids, t_w):
        with torch.no_grad():
            for k, m in models.items():
                c = m(f)["concepts"].double()
                sums[k][0] = sums[k][0] + c.sum(0)
                sums[k][1] = sums[k][1] + (c ** 2).sum(0)
                sums[k][2] += c.shape[0]
    pm, ps = W["proj_mean"].reshape(-1).double(), W["proj_std"].reshape(-1).double()
    forensic = {}
    for k, (s1, s2, n) in sums.items():
        mu = s1 / n
        sd = ((s2 / n - mu ** 2) * n / (n - 1)).clamp_min(0).sqrt()
        corr = lambda a, b: float(torch.corrcoef(torch.stack([a, b]))[0, 1])
        forensic[k] = {"mean_corr": corr(mu, pm), "std_corr": corr(sd, ps),
                       "mean_median_rel_err": float(((mu - pm).abs() / pm.abs().clamp_min(1e-8)).median()),
                       "std_median_rel_err": float(((sd - ps).abs() / ps.abs().clamp_min(1e-8)).median())}
    res["n_train"] = len(t_ids)
    res["forensic_proj_stats"] = forensic
    (HERE / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(forensic, indent=1))


if __name__ == "__main__":
    main()

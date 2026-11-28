#!/usr/bin/env python
"""RQ2 pixels for CUB / SkinCon / Derm7pt / ImageNet (added 2026-10-20; CUB + severities 2/4 in v2). Project env, CPU.

Writes the exact uint8 inputs of the cached cells for the RQ2 population to
<px_root>/<ds>/{clean,<corr>_s<sev>}.npy (NHWC, population order) via cbm.cfm.pixels
(the shared producer every family's cells were cut from). Clean images are in the corrupted cells'
frame: skin sets = derm7pt.data.clean_image (as their cached clean z); ImageNet = Resize256 +
CenterCrop224 (the ImageNet-C frame; the cached clean z used CLIP's 224 crop, so clean is not
z-gated for the LeGrad families on ImageNet). meta.json = {ids, classes, conditions,
y[fam], model_dir[fam]} with y in each family's own label convention.

    PYTHONHASHSEED=0 python write_pixels.py --dataset skincon --units all
    PYTHONHASHSEED=0 python write_pixels.py --dataset imagenet --units clean,random_pixel_dropout,...
E12 (2026-11-08): --dataset partimagenet = PartImageNet_Seg val + test minus the 50k pool (partimagenet.py), clean =
Resize256 + CenterCrop224 of the staged JPEG, corruptions generated from that clean frame with the CUB cells' recipe
(apply_hendrycks_imagenet / _apply_sensor, seed hash((id, corruption, severity))): ImageNet-C files do not cover
ImageNet train images, so this is the one ImageNet-frame population whose corruptions the thesis generates.
Severities = the dataset's `severities` key (3, 5). Localization ground truth only, never accuracy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from cbm.cfm import pixels as P  # noqa: E402
from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from cbm.families import Family  # noqa: E402

CFG = yaml.safe_load((HERE / "config.yaml").read_text())
EMB_NAME = {"cub": "CUB", "skincon": "skincon", "derm7pt": "derm7pt", "imagenet": "ImageNet"}


def px_dir(ds: str) -> Path:
    return REPO / CFG["px_root"] / ds


def population(ds: str) -> tuple[list[str], list[str]]:
    """(ids, class strings) in population order."""
    if CFG["datasets"][ds]["population"] == "partimagenet_valtest_minus_pool":
        import partimagenet as PI
        pop = PI.population()
        return pop["ids"], pop["classes"]
    ids, classes = P.listing(ds, {"emb_name": EMB_NAME[ds]}, "test")
    pop = CFG["datasets"][ds]["population"]
    if pop == "full_test":
        return ids, classes
    cls = dict(zip(ids, classes))
    sub = list(torch.load(REPO / pop, map_location="cpu", weights_only=False)["image_ids"])
    return sub, [cls[i] for i in sub]


def clean_pixels(ds: str, ids: list[str], classes: list[str]) -> np.ndarray:
    if CFG["datasets"][ds].get("clean_crop") != "resize256_center224":
        return P.load_clean(ds, "test", ids, classes)
    from PIL import Image
    from torchvision import transforms as T
    tf = T.Compose([T.Resize(256), T.CenterCrop(224)])
    out = []
    for i, c in zip(ids, classes):
        with Image.open(_pin_path(i) if ds == "partimagenet" else P._clean_path(ds, "test", i, c)) as im:
            out.append(np.asarray(tf(im.convert("RGB"))))
    return np.stack(out)


_PIN_SPLIT: dict | None = None


def _pin_path(image_id: str) -> Path:
    global _PIN_SPLIT
    import partimagenet as PI
    if _PIN_SPLIT is None:
        pop = PI.population()
        _PIN_SPLIT = dict(zip(pop["ids"], pop["split"]))
    return PI.image_path(_PIN_SPLIT[image_id], image_id)


def pin_corrupted(ids: list[str], classes: list[str], corruption: str, severity: int) -> np.ndarray:
    """= cub_corruption_eval._build_cub_corrupt_fn on the PartImageNet clean frame (Resize256 + CenterCrop224)."""
    from corruptions.corruption_eval import _apply_sensor
    from corruptions.hendrycks_imagenet import HENDRYCKS_IMAGENET_TRANSFORMS, apply_hendrycks_imagenet
    out = []
    for i, c in zip(ids, classes):
        clean = clean_pixels("partimagenet", [i], [c])[0]
        seed = hash((i, corruption, severity)) & 0xFFFFFFFF
        out.append(apply_hendrycks_imagenet(clean, corruption, severity, seed=seed)
                   if corruption in HENDRYCKS_IMAGENET_TRANSFORMS else _apply_sensor(clean, corruption, severity, seed))
    return np.stack(out)


def write_meta(ds: str, ids: list[str], classes: list[str]) -> None:
    dst = px_dir(ds) / "meta.json"
    if dst.exists():
        return
    sevs = CFG["datasets"][ds].get("severities", CFG["severities"])
    conds = ["clean"] + [f"{c}_s{s}" for c in resolve_corruptions(CFG["corruption_set"]) for s in sevs]
    y, md = {}, {}
    if ds == "partimagenet":
        import partimagenet as PI
        pop = PI.population()
        assert pop["ids"] == ids
        for fam in CFG["datasets"][ds]["families"]:
            y[fam] = pop["y"]                                   # in1k sorted-wnid index = every ImageNet family's labels
            md[fam] = str(Family(CFG["datasets"][ds]["model_ds"], fam).model_dir)
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"dataset": ds, "ids": ids, "classes": classes, "conditions": conds, "y": y,
                                   "model_dir": md, "clean_crop": CFG["datasets"][ds]["clean_crop"],
                                   "split": pop["split"], "supercategory": pop["supercategory"],
                                   "dropped": pop["dropped"], "population": CFG["datasets"][ds]["population"],
                                   "use": PI.USE_NOTE}))
        os.replace(tmp, dst)
        return
    for fam in CFG["datasets"][ds]["families"]:
        F_ = Family(ds, fam)
        fid, _, fy = F_.clean("test")
        row = {i: r for r, i in enumerate(fid)}
        y[fam] = [int(fy[row[i]]) for i in ids]
        md[fam] = str(F_.model_dir)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps({"dataset": ds, "ids": ids, "classes": classes, "conditions": conds,
                               "y": y, "model_dir": md, "clean_crop": CFG["datasets"][ds].get("clean_crop", "dataset clean loader")}))
    os.replace(tmp, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(CFG["datasets"]))
    ap.add_argument("--units", default="all", help="'all' or comma list of clean / corruption names")
    ap.add_argument("--update-conditions", action="store_true",
                    help="E12 2026-11-09: rewrite meta.json `conditions` to the config severities once every pixel file exists")
    a = ap.parse_args()
    if a.update_conditions:
        dst = px_dir(a.dataset) / "meta.json"
        m = json.loads(dst.read_text())
        sevs = CFG["datasets"][a.dataset].get("severities", CFG["severities"])
        conds = ["clean"] + [f"{c}_s{s}" for c in resolve_corruptions(CFG["corruption_set"]) for s in sevs]
        missing = [c for c in conds if not (px_dir(a.dataset) / f"{c}.npy").exists()]
        assert not missing, f"pixels missing: {missing}"
        m["conditions"] = conds
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(m))
        os.replace(tmp, dst)
        print(f"[meta] {a.dataset}: {len(conds)} conditions", flush=True)
        return
    assert os.environ.get("PYTHONHASHSEED") == str(CFG["datasets"][a.dataset]["hashseed"]), "pin PYTHONHASHSEED"
    ids, classes = population(a.dataset)
    out = px_dir(a.dataset)
    out.mkdir(parents=True, exist_ok=True)
    write_meta(a.dataset, ids, classes)
    corrs = resolve_corruptions(CFG["corruption_set"])
    units = ["clean"] + corrs if a.units == "all" else a.units.split(",")
    sevs = CFG["datasets"][a.dataset].get("severities", CFG["severities"])
    for u in units:
        conds = ["clean"] if u == "clean" else [f"{u}_s{s}" for s in sevs]
        for cond in conds:
            dst = out / f"{cond}.npy"
            if dst.exists():
                continue
            arr = clean_pixels(a.dataset, ids, classes) if cond == "clean" else \
                pin_corrupted(ids, classes, u, int(cond.rsplit("_s", 1)[1])) if a.dataset == "partimagenet" else \
                P.load_corrupted(a.dataset, u, int(cond.rsplit("_s", 1)[1]), ids, classes)
            assert arr.shape == (len(ids), 224, 224, 3) and arr.dtype == np.uint8, arr.shape
            np.save(str(dst) + ".tmp.npy", arr)
            os.replace(str(dst) + ".tmp.npy", dst)
            print(f"[px] {a.dataset} {cond} {arr.shape}", flush=True)


if __name__ == "__main__":
    main()

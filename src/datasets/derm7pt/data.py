"""Derm7pt metadata, splits, clean-image loading, corrupted-cell generation.

Source: release_v0 (SFU registration; CC BY-NC-ND, no redistribution). Kept as
`derm7pt.tar` on the data workspace and staged to $TMPDIR by the sbatch
(DCBM_DERM7PT_DIR=$TMPDIR/release_v0) — never iterate the loose tree on Lustre.

Protocol:
- official case-level split: train 413 / valid 203 / test 395 (0-based meta rows)
- modality: dermoscopic image (`derm` column); clinical kept in the manifest
- task label: melanoma vs non_melanoma (any diagnosis containing "melanoma");
  sorted-class order → melanoma=0, non_melanoma=1
- 5-group diagnosis (BCC/MEL/MISC/NEV/SK, Kawahara grouping) + the 7 criteria
  kept per case for SL-CBM / PCBM-CAV / concept-accuracy RQ1
- image id = "case<NNNN>" (1-based case_num, zero-padded)
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

from datasets.paths import REPO_ROOT

WS_DIR = Path(os.environ.get("DCBM_DERM7PT_WS",
                             "data/derm7pt"))
SPLIT_DIR = REPO_ROOT / "experiments" / "derm7pt_baseline" / "splits"
SPLITS = {"train": "train_indexes.csv", "val": "valid_indexes.csv", "test": "test_indexes.csv"}

CRITERIA = ["pigment_network", "streaks", "pigmentation", "regression_structures",
            "dots_and_globules", "blue_whitish_veil", "vascular_structures"]

DIAG5 = {
    "basal cell carcinoma": "BCC",
    "blue nevus": "NEV", "clark nevus": "NEV", "combined nevus": "NEV",
    "congenital nevus": "NEV", "dermal nevus": "NEV", "recurrent nevus": "NEV",
    "reed or spitz nevus": "NEV",
    "dermatofibroma": "MISC", "lentigo": "MISC", "melanosis": "MISC",
    "miscellaneous": "MISC", "vascular lesion": "MISC",
    "seborrheic keratosis": "SK",
}

MANIFEST_COLS = ["image_id", "derm", "clinic", "label", "diagnosis", "diag5"] + CRITERIA


def derm7pt_dir() -> Path:
    """Staged release_v0 root (images/ + meta/). Set by the sbatch."""
    d = os.environ.get("DCBM_DERM7PT_DIR")
    if not d:
        raise RuntimeError("DCBM_DERM7PT_DIR unset — stage derm7pt.tar to $TMPDIR first")
    return Path(d)


def task_label(diagnosis: str) -> str:
    return "melanoma" if "melanoma" in diagnosis else "non_melanoma"


def diag5(diagnosis: str) -> str:
    return "MEL" if "melanoma" in diagnosis else DIAG5[diagnosis]


def build_manifests(meta_dir: Path = WS_DIR / "meta", out_dir: Path = SPLIT_DIR) -> dict:
    """meta.csv + official index files → <split>.tsv manifests. Returns counts."""
    rows = list(csv.DictReader(open(meta_dir / "meta.csv")))
    out_dir.mkdir(parents=True, exist_ok=True)
    counts, seen = {}, set()
    for split, fname in SPLITS.items():
        idx = [int(l.split(",")[-1]) for l in open(meta_dir / fname).read().split()[1:]]
        assert not seen & set(idx), f"{split} overlaps an earlier split"
        seen |= set(idx)
        with open(out_dir / f"{split}.tsv", "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(MANIFEST_COLS)
            for i in idx:
                r = rows[i]
                w.writerow([f"case{int(r['case_num']):04d}", r["derm"], r["clinic"],
                            task_label(r["diagnosis"]), r["diagnosis"], diag5(r["diagnosis"])]
                           + [r[c] for c in CRITERIA])
        counts[split] = len(idx)
    return counts


def read_manifest(split: str) -> list[dict]:
    return list(csv.DictReader(open(SPLIT_DIR / f"{split}.tsv"), delimiter="\t"))


def image_path(row: dict, modality: str = "derm") -> Path:
    return derm7pt_dir() / "images" / row[modality]


def clean_image(path: Path) -> np.ndarray:
    """224×224 uint8 RGB, Resize(256)+CenterCrop(224) — the CUB/ImageNet regime
    the Hendrycks-natural severities are calibrated for."""
    import torchvision.transforms as T
    from PIL import Image

    cc = T.Compose([T.Resize(256), T.CenterCrop(224)])
    with Image.open(path) as im:
        return np.asarray(cc(im.convert("RGB")))


def generate_cell(cfg: dict, corruption: str, severity: int, out: Path) -> None:
    """Derm7pt test cell (dermoscopic by default) → generate_cell_from_paths."""
    rows = sorted(read_manifest(cfg.get("eval_split", "test")), key=lambda r: r["image_id"])
    paths = {r["image_id"]: image_path(r, cfg.get("modality", "derm")) for r in rows}
    generate_cell_from_paths(cfg, paths, corruption, severity, out)


def generate_cell_from_paths(cfg: dict, paths: dict, corruption: str, severity: int,
                             out: Path) -> None:
    """Corrupt every image in `paths` (id → file) in memory, CLIP-encode, cache z.

    Shared by Derm7pt and SkinCon. Mirrors lfcbm.cells.generate_cub_cell: clean =
    Resize(256)+CenterCrop(224), per-image seed hash((id, corruption, severity))
    (pin PYTHONHASHSEED=0), Hendrycks-natural via apply_hendrycks_imagenet, sensor
    via _apply_sensor, same CLIP forward. Ids in sorted order. Skip-if-exists.
    """
    import torch

    from corruptions.corruption_eval import (
        _apply_sensor, _clip_forward_factory, _load_clip,
    )
    from corruptions.hendrycks_imagenet import (
        HENDRYCKS_IMAGENET_TRANSFORMS, apply_hendrycks_imagenet,
    )
    from common.seeding import set_all_seeds

    if out.exists():
        print(f"[cell] {out.name} exists, skipping")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    set_all_seeds(int(cfg.get("forward_seed", 42)))
    ids = sorted(paths)

    def corrupt(batch_ids):
        imgs = []
        for i in batch_ids:
            clean = clean_image(paths[i])
            seed = hash((i, corruption, severity)) & 0xFFFFFFFF
            if corruption in HENDRYCKS_IMAGENET_TRANSFORMS:
                imgs.append(apply_hendrycks_imagenet(clean, corruption, severity, seed=seed))
            else:
                imgs.append(_apply_sensor(clean, corruption, severity, seed))
        return np.stack(imgs)

    model, preprocess = _load_clip("cuda", clip_arch=cfg.get("clip_name", "ViT-B/16"))
    fwd = _clip_forward_factory(model, preprocess, "cuda")
    bs = int(cfg.get("embed_batch_size", 128))
    z = torch.cat([fwd(corrupt(ids[s:s + bs])) for s in range(0, len(ids), bs)]).float()
    torch.save({"clip_emb": z, "image_ids": ids}, out)
    print(f"[cell] wrote {out} n={len(ids)}")

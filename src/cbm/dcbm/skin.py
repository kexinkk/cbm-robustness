"""DCBM on the small binary skin datasets (Derm7pt, SkinCon) — 

One registry + a wrapped upstream `CBM` so the DCBM bank/head for the two new
datasets is built by the *unedited* fork (`third_party/DCBM/utils/dcbm.py`), exactly like
CUB. The fork has no `derm7pt`/`skincon` branches in its per-dataset name tables
(construct_paths / get_image_concept_names / load_concepts), so `SkinCBM`
overrides only those three path resolvers; clustering, medoid centroids,
softmax projection, StandardScaler and the L1 linear-probe training loop are the
upstream methods, untouched.

Casing (gotchas #6/#8): one lowercase token per dataset everywhere — it matches
the clean embeddings already on disk (`images_derm7pt_*`, `images_skincon_*`):

    Embeddings/images_<tok>_{train,val,test}_CLIP-ViT-B16.torch
    Embeddings/subsets/<tok>/<tok>_rand_all.txt        (ALL train ids, one per line)
    Segments/segcrop_<tok>_SAM2_CLIP-ViT-B16.torch
    Segments/<tok>_SAM2_crops_shard<i>of<N>.tar -> <tok>_SAM2/crops/<label>/<id>_OUT_CROP_<i>_X_.jpg
    Segments/stats/<tok>_SAM2_STATS[_shardNofM].torch

Subset = all train images (`rand_all`): Derm7pt train is 413 and SkinCon 2,326,
so a per-class cap of 50 would throw away most of the data the bank can see; the
CUB precedent (`CUB_rand_30` = full train) is the same choice.

Upstream crop-pool semantics (inherited, documented, not changed): the fork's
subset filter keeps the FIRST crop key per subset image (`break` after the first
substring match, dcbm.py load_concepts), so the K-means pool = #train images with
>=1 SAM2 crop, not #crops. CUB: 5,274 pooled of 36,276 crops.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from datasets.paths import EXPERIMENTS_DIR

DCBM_REPO = Path(os.environ.get("DCBM_REPO", Path.home() / "DCBM"))
EMB_DIR = DCBM_REPO / "data" / "Embeddings"
SEG_DIR = DCBM_REPO / "data" / "Segments"
MODEL_TAG = "CLIP-ViT-B16"
SEG_TECH = "SAM2"
SUBSET_N = "all"

DATASETS = {
    # tok: positive class (sorted-class index 0 for both), label names
    "derm7pt": {"classes": ["melanoma", "non_melanoma"]},
    "skincon": {"classes": ["malignant", "non_malignant"]},
}


def check(ds: str) -> str:
    if ds not in DATASETS:
        raise ValueError(f"unknown skin dataset {ds!r}; expected one of {list(DATASETS)}")
    return ds


def emb_file(ds: str, split: str) -> Path:
    return EMB_DIR / f"images_{check(ds)}_{split}_{MODEL_TAG}.torch"


def subset_file(ds: str) -> Path:
    return EMB_DIR / "subsets" / ds / f"{check(ds)}_rand_{SUBSET_N}.txt"


def segcrop_file(ds: str) -> Path:
    return SEG_DIR / f"segcrop_{check(ds)}_{SEG_TECH}_{MODEL_TAG}.torch"


def crops_tar(ds: str) -> Path:
    return SEG_DIR / f"{check(ds)}_{SEG_TECH}_crops_shard0of1.tar"  # skincon: shard{i}of4


def crops_dirname(ds: str) -> str:
    return f"{check(ds)}_{SEG_TECH}"


def stats_glob(ds: str) -> str:
    return f"{check(ds)}_{SEG_TECH}_STATS*.torch"


def split_dir(ds: str) -> Path:
    return EXPERIMENTS_DIR / f"{check(ds)}_baseline" / "splits"


def read_manifest(ds: str, split: str) -> list[dict]:
    if check(ds) == "derm7pt":
        from datasets.derm7pt.data import read_manifest as rm
    else:
        from datasets.skincon.data import read_manifest as rm
    return rm(split)


def source_image(ds: str, row: dict) -> Path:
    """Staged ($TMPDIR) full-resolution source image for SAM2 (dermoscopic for Derm7pt)."""
    if check(ds) == "derm7pt":
        from datasets.derm7pt.data import image_path
        return image_path(row, "derm")
    from datasets.skincon.data import image_path
    return image_path(row)


# -----------------------------------------------------------------------------
# Wrapped upstream CBM
# -----------------------------------------------------------------------------
def skin_cbm_class(dcbm_repo: Path | None = None):
    """Return a `CBM` subclass with derm7pt/skincon path tables. Import is lazy so
    the caller controls seeding around upstream's module-level manual_seed(5)."""
    from cbm.dcbm.bridge import import_cbm

    CBM = import_cbm(dcbm_repo)

    class SkinCBM(CBM):  # noqa: D401 — thin path-table override only
        def construct_paths(self):
            ds, m = self.dataset, self.clip_model
            for split, attr in (("train", "embeddings_path_train"),
                                ("val", "embeddings_path_val"),
                                ("test", "embeddings_path_test")):
                p = Path(self.embeddings_path) / f"images_{ds}_{split}_{m}.torch"
                if not p.exists():
                    raise FileNotFoundError(p)
                setattr(self, attr, str(p))

        def get_image_concept_names(self, concept_path, concept_per_class):
            # Same file convention as upstream, but RAISE on a missing file instead of
            # the silent [] (gotcha #8).
            self.class_num = concept_per_class
            p = Path(concept_path) / self.dataset / f"{self.dataset}_rand_{concept_per_class}.txt"
            if not p.exists():
                raise FileNotFoundError(f"subset file missing: {p}")
            with open(p) as f:
                return [ln.strip().split(".")[0] for ln in f if ln.strip()]

        def load_concepts(self, segment_path, segmentation_technique, concept_name,
                          selected_image_concepts=None, concept_per_class=None, crop=False):
            # Upstream non-imagenet branch, verbatim semantics (first matching crop per
            # subset image), with the derm7pt/skincon filename.
            from tqdm import tqdm
            assert not crop and concept_name is None
            self.segmentation_technique = segmentation_technique
            self.concept_name = concept_name
            path = os.path.join(segment_path,
                                f"segcrop_{self.dataset}_{segmentation_technique}_{self.clip_model}.torch")
            concepts_dict = torch.load(path, weights_only=False)
            print("Concepts loaded from ", path)
            if selected_image_concepts is not None and concept_per_class is not None:
                names = set(self.get_image_concept_names(selected_image_concepts, concept_per_class))
                sel = {}
                for key in tqdm(sorted(names)):
                    for seg_key in concepts_dict:
                        if key in seg_key:
                            sel[seg_key] = concepts_dict[seg_key]
                            break
                concepts_dict = sel
            keys = list(concepts_dict.keys())
            arr = [concepts_dict[k][0].cpu().numpy() for k in keys]
            self.image_segments = np.array([a for a in arr if len(a.shape) > 0])
            self.image_segments_names = keys
            if len(keys) == 0:
                raise RuntimeError("empty concept pool after subset filter")

    return SkinCBM


def build_skin_cbm(ds: str, *, seed: int, device: str, dcbm_repo: Path | None = None):
    """Seed-disciplined constructor (mirrors dcbm_bridge.build_cbm)."""
    from common.seeding import set_all_seeds

    set_all_seeds(seed)
    SkinCBM = skin_cbm_class(dcbm_repo)
    set_all_seeds(seed)
    cbm = SkinCBM(embeddings_path=str(EMB_DIR) + "/", dataset=check(ds), model=MODEL_TAG,
                  class_labels_path=None, device=device)
    set_all_seeds(seed)
    return cbm


# -----------------------------------------------------------------------------
# Binary metrics — identical definition to experiments/zs_lp_baseline/run_zs_lp.py
# -----------------------------------------------------------------------------
def metrics(logits: torch.Tensor, y: torch.Tensor) -> dict:
    from sklearn.metrics import roc_auc_score

    logits, y = logits.float().cpu(), y.long().cpu()
    pred = logits.argmax(1)
    rec = [float((pred[y == c] == c).float().mean()) for c in range(logits.shape[1]) if (y == c).any()]
    return {"acc": float((pred == y).float().mean()),
            "bal_acc": sum(rec) / len(rec),
            "auc": float(roc_auc_score(y.numpy(), logits.softmax(1)[:, 1].numpy()))}

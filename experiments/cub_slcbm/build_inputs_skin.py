#!/usr/bin/env python
"""SL-CBM inputs for SkinCon / Derm7pt on OpenAI CLIP ViT-B/16 (added 2026-10-07). Main env.

Same format as build_inputs.py (CUB), so the fork's pcbm.data.cub.load_cub_data reads them:
  pkls  Koh-style records on OUR split (experiments/<ds>_baseline/splits/{train,val,test}.tsv);
        class_label = index in sorted class order (class 0 = malignant / melanoma, the positive
        class everywhere else in the study); attribute_label = the image's OWN dataset concept
        labels (image-level, not class-level as on CUB). img_path = "CUB_200_2011/<rel>", the
        prefix the fork's CUBDataset strips; <rel> is relative to the staged image root.
  bank  {readable name: (unit CLIP-text embedding [1,512], None, None, 0, {})}, PCBM multimodal
        format, OpenAI ViT-B/16 text encoder, same order as attribute_label.

Concepts = the PCBM-CAV concept sets (author, 2026-10-07), so SL-CBM and PCBM-CAV stay paired:
  skincon  the 22 SkinCon concepts with >= 50 images (splits/concepts_ge50.txt)
  derm7pt  PCBM's 8 binarized 7-point concepts (post-hoc-cbm data/concept_loaders.py::
           derm7pt_concept_loaders); the "opposite" value (PCBM: -1) and absent are 0 here.
--concept-set all (concept-count ablation, author 2026-10-13): every labelled concept instead
  skincon  all 48 SkinCon concepts (5-1,000+ positives each)
  derm7pt  the 7 checklist criteria, each binarized absent (0) vs any other value (1)
  -> <ds>_allconcepts_processed/ and bank ..._<ds>_allconcepts<K>.pkl; nothing paired is touched.
--concept-set values (Derm7pt only, author 2026-10-13): PCBM's 8 + the 13 checklist values PCBM drops
  with >= 1 train positive (pigmentation 3, regression subtypes 3, vascular 7) = 21, paired with
  src/cbm/pcbm/skin_cav.py concept_set "values" -> <ds>_valueconcepts_processed/.

--concept-set llm | llm_nolab (both sets, author 2026-10-24): the LF-CBM LLM concept list of the dataset
  (experiments/<ds>_lfcbm_genericity/model_seed1/concepts.txt; Derm7pt 293, SkinCon 1916), the list PCBM-mmL
  uses, so the two stay paired. No image-level labels exist, so attribute_label = CLIP soft pseudo-labels:
  cos(z_image, text_c) on the cached OpenAI CLIP ViT-B/16 z, min-max scaled per concept over TRAIN to [0, 1]
  (val / test with the train range, clipped) — the sigmoid-prediction space of the fork's L1 concept loss.
  llm_nolab writes identical inputs; train_slcbm.py drops the concept loss (lambda2 = 0) for it (ablation).

Outputs -> DATA_DIR/checkpoints/slcbm/<ds>_processed/{train,val,test}.pkl + attributes.json,
           DATA_DIR/checkpoints/slcbm/concept_banks/multimodal_concept_openai_ViT-B-16_<ds><K>.pkl

    python build_inputs_skin.py --dataset skincon [--concept-set all]
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from datasets.paths import DATA_DIR, EXPERIMENTS_DIR  # noqa: E402

OUT = DATA_DIR / "checkpoints" / "slcbm"

# PCBM's Derm7pt concepts, in its order: name -> (column, value that makes it 1)
DERM7PT_CONCEPTS = {
    "BWV": ("blue_whitish_veil", {"present"}),
    "RegularDG": ("dots_and_globules", {"regular"}),
    "IrregularDG": ("dots_and_globules", {"irregular"}),
    "RegressionStructures": ("regression_structures", None),     # None = any value except "absent"
    "IrregularStreaks": ("streaks", {"irregular"}),
    "RegularStreaks": ("streaks", {"regular"}),
    "AtypicalPigmentNetwork": ("pigment_network", {"atypical"}),
    "TypicalPigmentNetwork": ("pigment_network", {"typical"}),
}
DERM7PT_TEXT = {"BWV": "blue whitish veil", "RegularDG": "regular dots and globules",
                "IrregularDG": "irregular dots and globules", "RegressionStructures": "regression structures",
                "IrregularStreaks": "irregular streaks", "RegularStreaks": "regular streaks",
                "AtypicalPigmentNetwork": "atypical pigment network",
                "TypicalPigmentNetwork": "typical pigment network"}


# --concept-set values on Derm7pt: PCBM's 8 + these (same names / order as pcbm/skin_cav.DERM_VALUE_EXTRA)
DERM7PT_VALUE_EXTRA = {
    "PigmentationDiffuseIrregular": ("pigmentation", {"diffuse irregular"}, "diffuse irregular pigmentation"),
    "PigmentationDiffuseRegular": ("pigmentation", {"diffuse regular"}, "diffuse regular pigmentation"),
    "PigmentationLocalizedIrregular": ("pigmentation", {"localized irregular"}, "localized irregular pigmentation"),
    "RegressionBlueAreas": ("regression_structures", {"blue areas"}, "blue regression areas"),
    "RegressionWhiteAreas": ("regression_structures", {"white areas"}, "white scar-like regression areas"),
    "RegressionCombinations": ("regression_structures", {"combinations"}, "blue and white regression areas"),
    "VascularArborizing": ("vascular_structures", {"arborizing"}, "arborizing vessels"),
    "VascularComma": ("vascular_structures", {"comma"}, "comma vessels"),
    "VascularDotted": ("vascular_structures", {"dotted"}, "dotted vessels"),
    "VascularHairpin": ("vascular_structures", {"hairpin"}, "hairpin vessels"),
    "VascularLinearIrregular": ("vascular_structures", {"linear irregular"}, "linear irregular vessels"),
    "VascularWithinRegression": ("vascular_structures", {"within regression"}, "vessels within regression"),
    "VascularWreath": ("vascular_structures", {"wreath"}, "wreath vessels"),
}
# --concept-set all on Derm7pt: the 7 criteria, present = any value except "absent"
DERM7PT_CRITERIA = ["pigment_network", "streaks", "pigmentation", "regression_structures",
                    "dots_and_globules", "blue_whitish_veil", "vascular_structures"]
SKINCON_BASE_COLS = {"image_id", "label", "three_partition_label", "fitzpatrick_scale"}


SUFFIX = {"paired": "", "all": "_allconcepts", "values": "_valueconcepts",   # concept-count ablation paths (2026-10-13)
          "llm": "_llmconcepts", "llm_nolab": "_llmconcepts_nolab"}             # LLM list (2026-10-24)


def llm_concepts(ds: str) -> list[str]:
    f = EXPERIMENTS_DIR / f"{ds}_lfcbm_genericity" / "model_seed1" / "concepts.txt"   # identical across LF-CBM seeds
    return [c.strip() for c in f.read_text().splitlines() if c.strip()]


def clip_pseudo_labels(ds: str, text_emb: torch.Tensor, rows: dict) -> dict:
    """{split: [N, K] soft labels} = per-concept min-max (train range) of cos(z, text), clipped to [0, 1]."""
    from cbm.pcbm.core import load_emb_split
    sims = {}
    for split, rs in rows.items():
        ids, X, _, _ = load_emb_split(ds, split)
        z = dict(zip(ids, X.float()))
        Z = torch.stack([z[r["image_id"]] for r in rs])
        sims[split] = (Z / Z.norm(dim=1, keepdim=True)) @ text_emb.t()
    lo, hi = sims["train"].min(0).values, sims["train"].max(0).values
    return {s: ((v - lo) / (hi - lo).clamp_min(1e-12)).clamp(0, 1) for s, v in sims.items()}


def variant(ds: str, concept_set: str) -> str:
    """Path stem: `<ds>` for the paired set, `<ds><SUFFIX>` for the ablations."""
    return ds + SUFFIX[concept_set]


def concepts(ds: str, concept_set: str = "paired") -> tuple[list[str], list[str]]:
    """(concept keys, CLIP-text phrases)."""
    if concept_set in ("llm", "llm_nolab"):
        keys = llm_concepts(ds)
        return keys, list(keys)
    if ds == "skincon":
        if concept_set == "all":   # every concept column of the split files, in file order
            head = open(EXPERIMENTS_DIR / "skincon_baseline" / "splits" / "train.tsv").readline().rstrip("\n").split("\t")
            keys = [k for k in head if k not in SKINCON_BASE_COLS]
        else:
            keys = (EXPERIMENTS_DIR / "skincon_baseline" / "splits" / "concepts_ge50.txt").read_text().split("\n")[:-1]
        text = [re.sub(r"\s+", " ", re.sub(r"[()/]", " ", k)).strip().lower() for k in keys]   # Brown(Hyperpigmentation) -> brown hyperpigmentation
        return keys, text
    if concept_set == "all":
        return list(DERM7PT_CRITERIA), [k.replace("_", " ") for k in DERM7PT_CRITERIA]
    if concept_set == "values":
        keys = list(DERM7PT_CONCEPTS) + list(DERM7PT_VALUE_EXTRA)
        return keys, [DERM7PT_TEXT[k] for k in DERM7PT_CONCEPTS] + [v[2] for v in DERM7PT_VALUE_EXTRA.values()]
    keys = list(DERM7PT_CONCEPTS)
    return keys, [DERM7PT_TEXT[k] for k in keys]


def labels(ds: str, row: dict, keys: list[str]) -> list[int]:
    if ds == "skincon":
        return [int(row[k]) for k in keys]
    if keys == DERM7PT_CRITERIA:
        return [int(row[k] != "absent") for k in keys]
    out = []
    for k in keys:
        col, pos = DERM7PT_CONCEPTS[k] if k in DERM7PT_CONCEPTS else DERM7PT_VALUE_EXTRA[k][:2]
        v = row[col]
        out.append(int(v != "absent") if pos is None else int(v in pos))
    return out


def rel_path(ds: str, row: dict) -> str:
    """Image path relative to the staged root ($DCBM_SKINCON_DIR | $DCBM_DERM7PT_DIR)."""
    return f"fitz17k_images/{row['image_id']}.jpg" if ds == "skincon" else f"images/{row['derm']}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("skincon", "derm7pt"))
    ap.add_argument("--concept-set", default="paired", choices=tuple(SUFFIX))
    a = ap.parse_args()
    ds = a.dataset
    keys, text = concepts(ds, a.concept_set)
    sp = EXPERIMENTS_DIR / f"{ds}_baseline" / "splits"
    rows = {s: list(csv.DictReader(open(sp / f"{s}.tsv"), delimiter="\t")) for s in ("train", "val", "test")}
    classes = sorted({r["label"] for r in rows["train"]})
    proc = OUT / f"{variant(ds, a.concept_set)}_processed"
    proc.mkdir(parents=True, exist_ok=True)
    import clip
    model, _ = clip.load("ViT-B/16", device="cpu", jit=False)
    with torch.no_grad():
        t = torch.cat([model.encode_text(clip.tokenize(text[i:i + 256], truncate=True)).float() for i in range(0, len(text), 256)])
    t = t / t.norm(dim=-1, keepdim=True)
    soft = clip_pseudo_labels(ds, t, rows) if a.concept_set in ("llm", "llm_nolab") else None
    stats = {}
    for split, rs in rows.items():
        recs = [{"id": r["image_id"], "img_path": f"CUB_200_2011/{rel_path(ds, r)}",
                 "class_label": classes.index(r["label"]),
                 "attribute_label": (lab := (soft[split][n].tolist() if soft is not None else labels(ds, r, keys))),
                 "attribute_certainty": [4] * len(lab), "uncertain_attribute_label": lab} for n, r in enumerate(rs)]
        with open(proc / f"{split}.pkl", "wb") as fh:
            pickle.dump(recs, fh)
        stats[split] = {"n": len(recs), "positives_per_concept": [sum(r["attribute_label"][j] for r in recs)
                                                                   for j in range(len(keys))]}
        print(f"[pkl] {ds} {split}: {len(recs)} records, {len(keys)} concepts", flush=True)

    bank = {txt: (t[i:i + 1].numpy(), None, None, 0, {}) for i, txt in enumerate(text)}
    assert len(bank) == len(keys), "duplicate readable names"
    bdir = OUT / "concept_banks"
    bdir.mkdir(parents=True, exist_ok=True)
    bp = bdir / f"multimodal_concept_openai_ViT-B-16_{variant(ds, a.concept_set)}{len(keys)}.pkl"
    with open(bp, "wb") as fh:
        pickle.dump(bank, fh)
    (proc / "attributes.json").write_text(json.dumps({"concepts": keys, "bank_texts": text, "classes": classes,
                                                      "split_stats": stats,
                                                      "labels": "clip_soft_minmax_train" if soft is not None
                                                      else "dataset"}, indent=1))
    print(f"[bank] {bp} ({len(bank)} concepts): {text[:10]}")


if __name__ == "__main__":
    main()

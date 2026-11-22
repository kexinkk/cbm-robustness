#!/usr/bin/env python
"""SL-CBM inputs for CUB on OpenAI CLIP ViT-B/16 (added 2026-10-03). Main env.

SL-CBM's CUB path (`--dataset spss_cub`, utils/common_utils.py) reads Koh et al.'s
`class_attr_data_10/{train,test}.pkl` through pcbm.data.cub.CUBDataset and a PCBM-format
multimodal concept bank. Neither ships for ViT-B/16, so both are rebuilt here:

  pkls  Koh-style records on OUR split (train = cub_baseline/splits/train.txt 5394,
        test = test.txt 5794); attribute_label = the image's CLASS-level label from the
        same Koh 112-attribute set + class-level vote as PCBM-CAV (pcbm/cub_attributes.py) on our
        split). class_label = index in classes.txt order (== sorted class dirs).
  bank  {readable name: (unit CLIP-text embedding [1,512], None, None, 0, {})}: PCBM's
        learn_concepts_multimodal format, OpenAI ViT-B/16 text encoder, same 112
        attributes in the same order as attribute_label.

Outputs -> DATA_DIR/checkpoints/slcbm/cub_processed/{train,test}.pkl,
           DATA_DIR/checkpoints/slcbm/concept_banks/multimodal_concept_openai_ViT-B-16_cub112.pkl
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from datasets.cub_parts import _tables  # noqa: E402
from datasets.paths import DATA_DIR, EXPERIMENTS_DIR  # noqa: E402
from cbm.pcbm.cub_attributes import class_attribute_labels, kept_attribute_names  # noqa: E402

OUT = DATA_DIR / "checkpoints" / "slcbm"


def readable(attr: str) -> str:
    """'has_bill_shape::dagger' -> 'dagger bill shape' (CLIP-text prompt for the bank)."""
    group, value = attr.removeprefix("has_").split("::")
    value = value.replace("_", " ").replace("-", " ")
    return f"{value} {group.replace('_', ' ')}"


def main() -> None:
    keep, classes, label = class_attribute_labels()
    names = kept_attribute_names(keep)
    cidx = {c: i for i, c in enumerate(classes)}
    idx_to_file, file_to_idx, _, _ = _tables()
    proc = OUT / "cub_processed"
    proc.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        rows = (EXPERIMENTS_DIR / "cub_baseline" / "splits" / f"{split}.txt").read_text().splitlines()
        recs = []
        for r in rows:
            if not r.strip():
                continue
            f, cls = r.split("\t")
            rel = idx_to_file[file_to_idx[f]]
            assert rel.split("/")[0] == cls, (f, cls, rel)
            lab = label[cidx[cls]].astype(int).tolist()
            recs.append({"id": file_to_idx[f], "img_path": f"CUB_200_2011/images/{rel}",
                         "class_label": cidx[cls], "attribute_label": lab,
                         "attribute_certainty": [4] * len(lab), "uncertain_attribute_label": lab})
        with open(proc / f"{split}.pkl", "wb") as fh:
            pickle.dump(recs, fh)
        print(f"[pkl] {split}: {len(recs)} records, {len(names)} attributes")

    import clip
    model, _ = clip.load("ViT-B/16", device="cpu", jit=False)
    texts = [readable(n) for n in names]
    with torch.no_grad():
        t = model.encode_text(clip.tokenize(texts)).float()
    t = t / t.norm(dim=-1, keepdim=True)
    bank = {txt: (t[i:i + 1].numpy(), None, None, 0, {}) for i, txt in enumerate(texts)}
    assert len(bank) == len(names), "duplicate readable names"
    bdir = OUT / "concept_banks"
    bdir.mkdir(parents=True, exist_ok=True)
    bp = bdir / "multimodal_concept_openai_ViT-B-16_cub112.pkl"
    with open(bp, "wb") as fh:
        pickle.dump(bank, fh)
    (proc / "attributes.json").write_text(json.dumps({"attributes": names, "bank_texts": texts,
                                                      "attr_index_312": [int(i) for i in keep]}, indent=1))
    print(f"[bank] {bp} ({len(bank)} concepts), e.g. {texts[:3]}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""LF-CBM concept-set processor for the LLM-generated Derm7pt / SkinCon concepts.

Exact port of third_party/Label-free-CBM/GPT_conceptset_processor.ipynb, applied to the raw
output of scripts/data_prep/llm_gen_concepts.py:
  1. parse '-' lines of every response (both models, both samples, 3 prompt types);
  2. normalize: strip, unicode hyphens -> '-', lowercase, strip trailing punctuation;
  3. union with exact-string dedup;
  4. fork's conceptset_utils (imported unedited): remove_too_long(30),
     filter_too_similar_to_cls(0.85) with classes = diagnosis subjects + task
     class names, filter_too_similar(0.9). mpnet + CLIP ViT-B/16, cuda.
The CLIP-cutoff (0.25) and interpretability-cutoff (0.45) filters run later at
LF-CBM training time, not here.

Outputs (experiments/<ds>_concepts/): <ds>_filtered.txt, filter_report.json.

    sbatch -p gpu_a100_short -t 0:20:00 scripts/slurm/extract_gpu.sbatch \
        python scripts/data_prep/llm_filter_concepts.py --dataset derm7pt
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import re
import string
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
WS = Path("data")
LFCBM = Path.home() / "Label-free-CBM"
PTYPES = ("important", "around", "superclass")
MAX_LEN, CLASS_SIM_CUTOFF, OTHER_SIM_CUTOFF = 30, 0.85, 0.9
TASK_CLASSES = {"derm7pt": ["melanoma", "non-melanoma lesion"],
                "skincon": ["malignant skin lesion", "benign skin lesion"]}
HYPHENS = dict.fromkeys(map(ord, "‐‑‒–—―−⁃﹘﹣－"), "-")

# Derm7pt 7-point checklist criterion values (meta.csv), as concept phrases.
SEVEN_POINT = {
    "pigment_network": ["typical pigment network", "atypical pigment network"],
    "streaks": ["regular streaks", "irregular streaks"],
    "pigmentation": ["diffuse regular pigmentation", "diffuse irregular pigmentation",
                     "localized regular pigmentation", "localized irregular pigmentation"],
    "regression_structures": ["blue regression areas", "white regression areas",
                              "blue and white regression areas"],
    "dots_and_globules": ["regular dots and globules", "irregular dots and globules"],
    "blue_whitish_veil": ["blue-whitish veil"],
    "vascular_structures": ["arborizing vessels", "comma vessels", "dotted vessels",
                            "hairpin vessels", "linear irregular vessels",
                            "vessels within regression", "wreath vessels"],
}
SEVEN_POINT_KEYWORDS = {
    "pigment_network": [r"\bnetwork\b"], "streaks": [r"\bstreak", r"pseudopod", r"radial"],
    "pigmentation": [r"pigmentation", r"blotch"], "regression_structures": [r"regression", r"peppering", r"scar-like"],
    "dots_and_globules": [r"\bdots?\b", r"globul"], "blue_whitish_veil": [r"veil"],
    "vascular_structures": [r"vessel", r"vascular", r"telangiect"],
}


def load_gen():
    spec = importlib.util.spec_from_file_location("llm_gen_concepts", REPO / "scripts/data_prep/llm_gen_concepts.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def normalize(c: str) -> str:
    c = c.translate(HYPHENS).strip().lower()
    return c.rstrip(string.punctuation + " ").strip()


def parse(text: str) -> list[str]:
    out = []
    for line in text.translate(HYPHENS).splitlines():
        line = line.strip()
        if line.startswith("-"):
            c = normalize(line[1:])
            if c:
                out.append(c)
    return out


def skincon_names() -> list[str]:
    hdr = next(csv.reader(open(WS / "skincon/meta/annotations_fitzpatrick17k.csv")))
    return [h for h in hdr if h not in ("", "ImageID", "Do not consider this image")]


def skincon_aliases(name: str) -> list[str]:
    # "Brown(Hyperpigmentation)" -> brown, hyperpigmentation; "Purpura/Petechiae" -> both
    parts = re.split(r"[()/]", name)
    return [normalize(p) for p in parts if normalize(p)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=tuple(TASK_CLASSES))
    ap.add_argument("--models", nargs="+", default=["qwen3.8-27b", "gpt-oss-120b"])
    ap.add_argument("--seed", type=int, default=0)  # conceptset_utils only uses random for printing
    a = ap.parse_args()
    random.seed(a.seed)
    ds = a.dataset
    out = REPO / "experiments" / f"{ds}_concepts"
    gen = load_gen()
    subs = gen.subjects(ds)
    classes = [normalize(s) for s in subs] + TASK_CLASSES[ds]

    # 1-3: parse, normalize, union with provenance
    origin: dict[str, set[str]] = {}
    per_model, per_ptype, n_lines, n_resp, n_empty = {}, {}, 0, 0, 0
    for slug in a.models:
        mset = set()
        for pt in PTYPES:
            raw = json.loads((out / "raw" / slug / f"{pt}.json").read_text())
            assert set(raw) == set(subs), f"{slug}/{pt}: {len(raw)} of {len(subs)} subjects"
            for texts in raw.values():
                for t in texts:
                    n_resp += 1
                    cs = parse(t)
                    n_empty += not cs
                    n_lines += len(cs)
                    mset.update(cs)
                    per_ptype.setdefault(pt, set()).update(cs)
                    for c in cs:
                        origin.setdefault(c, set()).add(slug)
        per_model[slug] = mset
    concepts = set(origin)
    stages = {"responses": n_resp, "responses_without_dash_lines": n_empty,
              "parsed_lines": n_lines, "union_exact_dedup": len(concepts)}

    # 4: LF-CBM filters, fork imported unedited (its local clip/ package shadows openai-clip)
    sys.path.insert(0, str(LFCBM))
    import conceptset_utils as cu
    assert Path(cu.__file__).resolve().parent == LFCBM.resolve()
    concepts = cu.remove_too_long(concepts, MAX_LEN, 0)
    stages["remove_too_long_30"] = len(concepts)
    concepts = cu.filter_too_similar_to_cls(concepts, classes, CLASS_SIM_CUTOFF, "cuda", 0)
    stages["filter_too_similar_to_cls_0.85"] = len(concepts)
    concepts = cu.filter_too_similar(concepts, OTHER_SIM_CUTOFF, "cuda", 0)
    stages["filter_too_similar_0.9"] = len(concepts)
    (out / f"{ds}_filtered.txt").write_text("\n".join(concepts))

    # report: per-model contribution + cross-model overlap
    m1, m2 = a.models[0], a.models[-1]
    inter = per_model[m1] & per_model[m2]
    final = set(concepts)
    contrib = {s: {"unique_normalized": len(per_model[s]),
                   "only_this_model": len(per_model[s] - set().union(*(per_model[o] for o in a.models if o != s))),
                   "in_final": sum(s in origin[c] for c in final),
                   "in_final_only_this_model": sum(origin[c] == {s} for c in final)} for s in a.models}
    overlap = {"exact_intersection": len(inter),
               "exact_jaccard": round(len(inter) / max(1, len(per_model[m1] | per_model[m2])), 4),
               "final_from_both": sum(origin[c] >= set(a.models) for c in final),
               "final_fraction_from_both": round(
                   sum(origin[c] >= set(a.models) for c in final) / max(1, len(final)), 4)}

    # overlap with the dataset's expert concept vocabulary
    from sentence_transformers import SentenceTransformer
    mp = SentenceTransformer("all-mpnet-base-v2")
    fl = sorted(final)
    fe = mp.encode(fl, normalize_embeddings=True)

    def nearest(refs):
        re_ = mp.encode(refs, normalize_embeddings=True)
        sims = re_ @ fe.T
        return {r: {"nearest": fl[int(np.argmax(s))], "mpnet_cos": round(float(s.max()), 3)}
                for r, s in zip(refs, sims)}

    if ds == "derm7pt":
        refs = [p for v in SEVEN_POINT.values() for p in v]
        expert = {
            "reference": "Derm7pt 7-point checklist criterion values (meta.csv)",
            "exact_matches_in_final": sorted(final & set(refs)),
            "keyword_hits_in_final": {k: sorted(c for c in fl if any(re.search(p, c) for p in pats))
                                      for k, pats in SEVEN_POINT_KEYWORDS.items()},
            "nearest_per_reference": nearest(refs)}
        expert["criteria_covered_by_keyword"] = sum(bool(v) for v in expert["keyword_hits_in_final"].values())
    else:
        names = skincon_names()
        alias = {n: skincon_aliases(n) for n in names}
        hits = {n: sorted(c for c in fl if any(re.search(rf"\b{re.escape(x)}\b", c) for x in al))
                for n, al in alias.items()}
        expert = {
            "reference": f"SkinCon {len(names)} concept names (annotations_fitzpatrick17k.csv)",
            "exact_matches_in_final": sorted(n for n, al in alias.items() if final & set(al)),
            "word_hits_in_final": hits,
            "names_covered_by_word": sum(bool(v) for v in hits.values()),
            "nearest_per_reference": nearest([" / ".join(alias[n]) for n in names])}
        expert["n_exact"] = len(expert["exact_matches_in_final"])

    report = {"dataset": ds, "models": a.models, "classes_for_cls_filter": classes,
              "cutoffs": {"max_len": MAX_LEN, "class_sim": CLASS_SIM_CUTOFF, "other_sim": OTHER_SIM_CUTOFF,
                          "clip_cutoff_0.25_and_interpretability_0.45": "applied at LF-CBM training time"},
              "stage_counts": stages, "per_ptype_unique": {k: len(v) for k, v in per_ptype.items()},
              "per_model": contrib, "cross_model_overlap": overlap, "expert_vocab_overlap": expert,
              "final_origin": {c: sorted(origin[c]) for c in fl}}
    (out / "filter_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("stage_counts", "per_model", "cross_model_overlap")}, indent=1))


if __name__ == "__main__":
    main()

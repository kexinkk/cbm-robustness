"""Dataset / family registry and result loaders for the robustness notebooks (added 2026-10-07).

One place that knows, per dataset and
family: the deployed model, where its clean / per-cell scores live, and the verified paper
reference. Every loader returns None when a result is not on disk yet, so the notebooks
print a pending line instead of failing.

Deployed model = best seed by clean test score (top-1 on ImageNet / CUB, AUROC on the skin
sets), author rule 2026-10-04; model dirs come from experiments/post_hoc_adaptation_xfamily.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from datasets.paths import EXPERIMENTS_DIR

EXP = EXPERIMENTS_DIR
CORRS = ["motion_blur", "gaussian_noise", "jpeg_compression", "fog",               # natural
         "random_pixel_dropout", "salt_and_pepper", "sparse_random_occlusion",      # sensor-level
         "patch_masking", "row_column_dropout", "structured_pixel_dropout"]
SEVS = [1, 2, 3, 4, 5]
CELLS = [f"{c}_s{s}" for c in CORRS for s in SEVS]

DATASETS = {
    "imagenet": dict(name="ImageNet", task="1,000-class objects", split=(1_153_050, 128_117, 50_000),
                     classes=1000, metrics=["acc"], positive=None),
    "cub":      dict(name="CUB-200-2011", task="200 fine-grained birds", split=(5_394, 600, 5_794),
                     classes=200, metrics=["acc"], positive=None),
    "skincon":  dict(name="SkinCon", task="malignant vs benign (Fitzpatrick17k subset)", split=(2_326, 258, 646),
                     classes=2, metrics=["auc", "bal_acc"], positive="malignant, 96 / 646 = 15 %"),
    "derm7pt":  dict(name="Derm7pt", task="melanoma vs all other diagnoses (official split)", split=(413, 203, 395),
                     classes=2, metrics=["auc", "bal_acc"], positive="melanoma, 101 / 395 = 26 %"),
}
METRIC_NAME = {"acc": "top-1", "auc": "AUROC", "bal_acc": "balanced acc"}

FAMILIES = {   # key -> display name, concept-layer group, backbone, concept source
    "dcbm":     dict(name="DCBM", group="global", backbone="CLIP ViT-B/16 (OpenAI)",
                     concepts="SAM2 crop centroids (unnamed)"),
    "lfcbm":    dict(name="LF-CBM", group="global", backbone="CLIP ViT-B/16 (OpenAI)",
                     concepts="GPT concept list, learned projection"),
    "pcbm":     dict(name="PCBM", group="global", backbone="CLIP ViT-B/16 (OpenAI)",
                     concepts="CAV (CUB: Koh-112 attributes) / multimodal text (ImageNet: mmL)"),
    "pcbm_cav": dict(name="PCBM (Broden-CAV)", group="global", backbone="CLIP ViT-B/16 (OpenAI)",
                     concepts="Broden CAVs (ImageNet secondary)"),
    "cfm":      dict(name="CFM", group="local", backbone="OpenCLIP ViT-B/16 (LAION-2B) + DINOiser",
                     concepts="SAE dictionary on patch tokens, spatial max"),
    "slcbm":    dict(name="SL-CBM", group="local", backbone="open_clip ViT-B-16-quickgelu (OpenAI weights)",
                     concepts="Koh-112 attributes, concept saliency"),
    "salfcbm":  dict(name="SALF-CBM", group="local", backbone="CLIP ViT-B/16 (OpenAI) patch + CLS",
                     concepts="LF-CBM concept list, 7x7 spatial maps"),
}
REFS = {"zs": "CLIP ZS", "lp": "CLIP LP", "laion_zs": "LAION ZS", "laion_lp": "LAION LP"}

# Which family runs on which dataset in the paper scope, and what is still missing.
SCOPE = {
    "imagenet": ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm"],   # PCBM = mmL only; Broden-CAV dropped (author 2026-10-12)
    "cub":      ["dcbm", "lfcbm", "pcbm", "cfm", "slcbm", "salfcbm"],
    "skincon":  ["dcbm", "lfcbm", "pcbm", "cfm", "slcbm", "salfcbm"],
    "derm7pt":  ["dcbm", "lfcbm", "pcbm", "cfm", "slcbm", "salfcbm"],
}
NOT_TRAINED = {   # (dataset, family) -> why there is no deployed model yet
}

# Verified paper numbers (read from each paper's PDF, 2026-10-04 / 2026-10-07).
PAPER = {
    ("cub", "dcbm"):     (0.753, "CLIP ViT-B/16, SAM2", "DCBM Tab. 21 (no PCA)", True),
    ("cub", "lfcbm"):    (0.7431, "ResNet-18 trained on CUB", "LF-CBM Tab. 2", False),
    ("cub", "pcbm"):     (0.588, "ResNet-18 trained on CUB", "PCBM Tab. 1", False),
    ("cub", "cfm"):      (None, "CUB not evaluated", "CFM paper", False),
    ("cub", "slcbm"):    (0.609, "ResNet-18 pretrained", "SL-CBM Tab. 2", False),
    ("cub", "salfcbm"):  (0.7435, "ResNet-18 on CUB, sparse head", "SALF-CBM Tab. 1", False),
    ("imagenet", "dcbm"):     (0.704, "CLIP ViT-B/16, SAM2, k = 2048", "DCBM Tab. 21", True),
    ("imagenet", "lfcbm"):    (0.7195, "ResNet-50 trained on ImageNet", "LF-CBM Tab. 2", False),
    ("imagenet", "pcbm"):     (None, "ImageNet not evaluated", "PCBM", False),
    ("imagenet", "pcbm_cav"): (None, "ImageNet not evaluated", "PCBM", False),
    ("imagenet", "cfm"):      (0.786, "OpenCLIP ViT-B/16, 8k dictionary", "CFM Tab. 2", True),
    ("imagenet", "salfcbm"):  (0.767, "ViT-B/16 pre-trained on ImageNet, sparse, with CLS",
                               "SALF-CBM App. B.1, Fig. 8", False),
    ("imagenet", "zs"): (0.686, "CLIP ViT-B/16, 80-prompt ensemble", "CLIP Tab. 11", True),
    ("imagenet", "lp"): (0.802, "CLIP ViT-B/16 linear probe", "CLIP Tab. 10", True),
}
# None of the six families' papers report SkinCon or Derm7pt (checked per PDF, 2026-10-07).

# Experiments whose result files must exist before the registry entry resolves; printed when a file is missing.
PENDING_JOBS = {
    "fa_skincon": "run experiments/skincon_failure_analysis first",
    "fa_derm7pt": "run experiments/derm7pt_failure_analysis first",
    "topk": "run experiments/concept_topk_stability first",
}


def loadj(p) -> dict | None:
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def fa_dir(ds: str) -> Path:
    return EXP / f"{ds}_failure_analysis"


def _fa_key(fam: str) -> str:
    return fam   # pcbm_cav lives in imagenet_failure_analysis/pcbm_cav/


# ---------------------------------------------------------------------------- per-cell scores
def _from_summary(per_cell: dict, key: str) -> dict:
    return {c: {m: v[key][m] for m in ("acc", "bal_acc", "auc") if m in v[key]} for c, v in per_cell.items()}


def deployed_seed(ds: str, fam: str) -> int | None:
    """Best seed by clean test score for families with seed heads in a baseline summary."""
    src = _seed_source(ds, fam)
    if src is None:
        return None
    per_cell, prefix, metric = src
    seeds = {int(k[len(prefix):]): v[metric] for k, v in per_cell["clean"].items() if k.startswith(prefix)}
    return max(seeds, key=seeds.get) if seeds else None


def _seed_source(ds: str, fam: str):
    metric = "auc" if ds in ("skincon", "derm7pt") else "acc"
    if fam == "dcbm" and ds in ("skincon", "derm7pt"):
        d = loadj(EXP / f"{ds}_c_propagation" / "dcbm" / "summary.json")
        return (d["per_cell"], "head_seed", metric) if d else None
    if fam == "cfm":
        d = loadj(EXP / "cfm_baseline" / ds / "cfm" / "summary.json")
        return (d["per_cell"], "head_seed", metric) if d else None
    return None


def seed_scores(ds: str, fam: str) -> dict | None:
    """{seed: clean score} where several seeds exist on disk."""
    metric = "auc" if ds in ("skincon", "derm7pt") else "acc"
    if fam == "cfm" and ds in ("skincon", "derm7pt"):   # logit-difference AUROC (summary.json used tied float32 p[:,1])
        d = loadj(EXP / "cfm_baseline" / ds / "cfm" / "seed_auroc.json")   # scripts/rescore_skin_seed_auroc.py
        if d:
            return {int(k): v for k, v in d["seeds"].items()}
    if fam == "dcbm" and ds in ("imagenet", "cub"):
        d = loadj(EXP / f"{ds}_baseline" / "summary.json")
        accs = d["metrics"]["replication"]["test_accuracies"]
        return dict(enumerate(accs))
    if fam == "slcbm" and ds == "cub":
        return {0: 0.5970, 1: 0.5835, 2: 0.6087}   # clean test top-1, experiments/cub_slcbm/config.yaml header
    if fam == "salfcbm":   # ViT-B/16 seeds on every dataset (CUB / ImageNet top-1, skin AUROC)
        out = {}
        for s in (0, 1, 2):
            m = loadj(EXP / f"{ds}_salfcbm" / "clip_vitb16" / f"seed{s}_cc-1_bimage_interp-none" / "head_meta.json")
            if m:
                out[s] = m["test_auc"] if metric == "auc" else m["test_top1"]
        return out or None
    if fam == "lfcbm":     # seeds.json written by the LF-CBM eval stage (2026-10-11)
        d = loadj(EXP / f"{ds}_lfcbm_genericity" / "seeds.json")
        if d and "models" in d:
            return {int(k[len("model_seed"):]): v["test_top1"] for k, v in d["models"].items() if k.startswith("model_seed")}
        if d and "seeds" in d:
            return {int(k[len("model_seed"):]): v["test"]["auc"] for k, v in d["seeds"].items()}
    if fam == "pcbm":
        if ds in ("skincon", "derm7pt"):   # exp dir from the xfamily config (SkinCon-48 switch 2026-10-13)
            d = loadj(EXP / xfamily_entry(ds, "pcbm").get("exp", f"{ds}_pcbm_genericity") / "summary.json")
            return {int(k): v["test_auroc"] for k, v in d["per_seed"].items()} if d else None
        bank = {"cub": "cav_attr", "imagenet": "mmL"}[ds]
        out = {}
        for s in (0, 1, 2):
            m = loadj(EXP / f"{ds}_pcbm_genericity" / f"model_{bank}_seed{s}" / "head_meta.json")
            if m and "clean_test_top1" in m:   # final sparse head only (not the L2 sanity head)
                out[s] = m["clean_test_top1"]
        return out or None
    if fam == "slcbm" and ds in ("skincon", "derm7pt"):
        d = loadj(EXP / xfamily_entry(ds, "slcbm").get("exp", f"{ds}_slcbm") / "seed_comparison.json")
        return {int(k): v["auroc"] for k, v in d["seeds"].items()} if d else None
    src = _seed_source(ds, fam)
    if src:
        per_cell, prefix, _ = src
        return {int(k[len(prefix):]): v[metric] for k, v in per_cell["clean"].items() if k.startswith(prefix)}
    if fam in ("lp",):
        d = loadj(EXP / "zs_lp_baseline" / ds / "summary.json")
        if d:
            return {int(k[len("lp_seed"):]): v[metric] for k, v in d["per_cell"]["clean"].items()
                    if k.startswith("lp_seed")}
    if fam == "laion_lp":   # 3 seeds in cfm_baseline (ImageNet: full-train refit, 2026-10-11)
        sub = "laion_lp_fulltrain" if ds == "imagenet" else "laion_lp"
        d = loadj(EXP / "cfm_baseline" / ds / sub / "summary.json")
        if d:
            return {int(k[len("head_seed"):]): v[metric] for k, v in d["per_cell"]["clean"].items()
                    if k.startswith("head_seed")}
    return None


def xfamily_entry(ds: str, fam: str) -> dict:
    """The family's deployed-model entry for `ds` in the xfamily config ({} if absent)."""
    import yaml
    cfg = yaml.safe_load((EXP / "post_hoc_adaptation_xfamily" / "config.yaml").read_text())
    return cfg["families"].get(fam, {}).get(ds, {}) or {}


def deployed_ref_seed(ds: str, fam: str) -> int:
    """Seed of the deployed LP / LAION-LP head in the xfamily config (best clean test score, 2026-10-12)."""
    import re
    import yaml
    mdl = yaml.safe_load((EXP / "post_hoc_adaptation_xfamily" / "config.yaml").read_text())["families"][fam].get(ds, {}).get("model", "")
    m = re.search(r"seed(\d+)", mdl)
    return int(m.group(1)) if m else 0


def cell_scores(ds: str, fam: str) -> tuple[dict | None, str]:
    """({cell or 'clean': {acc, bal_acc, auc}}, source). Failure-analysis output.json
    (deployed head, full test) first; otherwise the baseline summaries of the same head."""
    o = loadj(fa_dir(ds) / _fa_key(fam) / "output.json")
    if o:
        return {c: {m: v[m] for m in ("acc", "bal_acc", "auc") if m in v} for c, v in o["cells"].items()}, \
            "failure_analysis/output.json"
    if fam in REFS:
        if fam in ("zs", "lp"):
            d = loadj(EXP / "zs_lp_baseline" / ds / "summary.json")
            key = "zs" if fam == "zs" else f"lp_seed{deployed_ref_seed(ds, 'lp')}"
        else:
            sub = "laion_lp_fulltrain" if (ds, fam) == ("imagenet", "laion_lp") else fam   # full-train LP (2026-10-11)
            d = loadj(EXP / "cfm_baseline" / ds / sub / "summary.json")
            key = next((k for k in d["per_cell"]["clean"] if k.startswith("head")), None) if d else None
            if d and fam == "laion_lp":   # the deployed seed of the xfamily config, not the first head
                key = f"head_seed{deployed_ref_seed(ds, 'laion_lp')}"
        if d and key in d["per_cell"]["clean"]:
            return _from_summary(d["per_cell"], key), "baseline summary"
        return None, "missing"
    src = _seed_source(ds, fam)
    if src:
        s = deployed_seed(ds, fam)
        return _from_summary(src[0], f"head_seed{s}"), f"baseline summary (seed {s})"
    return None, "missing"


def clean_score(ds: str, fam: str) -> dict | None:
    cs, _ = cell_scores(ds, fam)
    if cs:
        return cs["clean"]
    s = seed_scores(ds, fam)   # results being recomputed: fall back to the deployed (best) seed's clean score
    if s:
        return {("auc" if ds in ("skincon", "derm7pt") else "acc"): max(s.values())}
    return None


def task_summary(ds: str, fam: str) -> dict | None:
    """Clean, mean corrupted (50 cells), drop and per-severity means for each task metric."""
    cs, src = cell_scores(ds, fam)
    if not cs:
        return None
    out = {"source": src}
    for m in DATASETS[ds]["metrics"]:
        if m not in cs["clean"]:
            continue
        cl = cs["clean"][m]
        mc = float(np.mean([cs[c][m] for c in CELLS]))
        out[m] = {"clean": cl, "mean corrupted": mc, "drop": cl - mc,
                  **{f"sev {s}": float(np.mean([cs[f"{c}_s{s}"][m] for c in CORRS])) for s in SEVS}}
    return out


# ---------------------------------------------------------------------------- RQ1 pieces
def topk(ds: str, fam: str) -> dict | None:
    return loadj(EXP / "concept_topk_stability" / ds / f"{fam}.json")


def topk_reference(ds: str, fam: str) -> dict | None:
    """Same-class contribution Jaccard + head concentration (diagnose_contribution.py)."""
    return loadj(EXP / "concept_topk_stability" / ds / f"{fam}_contribution_reference.json")


def explanation_detail(ds: str, fam: str) -> dict | None:
    """Shown-explanation Jaccard (kept / flipped), J(B, D), NCC_0.95, top-5 share (run_explanation_detail.py)."""
    return loadj(EXP / "concept_topk_stability" / ds / f"{fam}_explanation_detail.json")


def decomp(ds: str, fam: str) -> dict | None:
    return loadj(fa_dir(ds) / _fa_key(fam) / "decomp.json")


def decomp_pm(ds: str, fam: str) -> dict | None:
    """Local families: four-term split p -> m -> c -> D (decomp_pm.json, 2026-10-14); None if not run."""
    return loadj(fa_dir(ds) / _fa_key(fam) / "decomp_pm.json")


def concept_auc(ds: str, key: str) -> dict | None:
    return loadj(fa_dir(ds) / key / "concept_auc.json")


def concept_auc_matched(ds: str, fam: str) -> dict | None:
    """Concept AUROC via the best-matching concept per attribute (run_concept_auc_matched.py)."""
    return loadj(fa_dir(ds) / fam / "concept_auc_matched.json")


# ---------------------------------------------------------------------------- RQ3 pieces (2026-10-24)
# experiments/post_hoc_adaptation_xfamily/recovery/<ds>/: <fam>.json (accuracy), <fam>_explain.json,
# conda_<fam>_<cell>.json. Full test set, 50 corrupted cells + clean, deployed models.
RQ3_DIR = EXP / "post_hoc_adaptation_xfamily" / "recovery"
RQ3_METHODS = {   # runner token -> name used in prose / figures
    "b0": "stock", "restd": "ReStd", "cr": "CR", "lpr": "LPR", "cr_lpr": "CR+LPR", "restd_refit": "ReStd+refit"}
RQ3_SOURCE_FREE = ("restd",)                          # no labels, no source data at test time
RQ3_CONDA = {"lpa": "CONDA-LPA", "csa": "CONDA-CSA", "csa_lpa": "CONDA-CSA+LPA"}
PENDING_JOBS["rq3"] = "see experiments/post_hoc_adaptation_xfamily/slurm_jobs.txt (2026-10-24 block)"


def recovery(ds: str, fam: str) -> dict | None:
    """Accuracy-mode summary: methods / methods_auc / methods_bal_acc (per severity), clean*, per_cell*."""
    return loadj(RQ3_DIR / ds / f"{fam}.json")


def recovery_explain(ds: str, fam: str) -> dict | None:
    """Explain-mode summary: per method jac_stab / jac_cost / jaccard5 / adapt_cost / corr_stability /
    phi_spear / same_class_ref / clean_acc, plus per_severity and per_cell."""
    return loadj(RQ3_DIR / ds / f"{fam}_explain.json")


def recovery_conda(ds: str, fam: str, cell: str) -> dict | None:
    return loadj(RQ3_DIR / ds / f"conda_{fam}_{cell}.json")


def recovery_scores(ds: str, fam: str, metric: str) -> dict | None:
    """{method: {"clean": x, "mean corrupted": y, "sev s": ...}} for metric acc | auc | bal_acc, incl. CONDA."""
    r = recovery(ds, fam)
    if r is None:
        return None
    key, ckey, pkey = ("methods", "clean", "per_cell") if metric == "acc" else \
        (f"methods_{metric}", f"clean_{metric}", f"per_cell_{metric}")
    out = {}
    for m in r[key]:
        cells = r[pkey][m]
        out[m] = {"clean": r[ckey][m], "mean corrupted": float(np.mean([cells[c] for c in CELLS])),
                  **{f"sev {s}": r[key][m][f"sev{s}"] for s in SEVS}}
    for cell in RQ3_CONDA:
        c = recovery_conda(ds, fam, cell)
        if c is None:
            continue
        ck = "conda" if metric == "acc" else f"conda_{metric}"
        cells = c["per_cell" if metric == "acc" else f"per_cell_{metric}"]["conda"]
        out[f"conda_{cell}"] = {"clean": c["clean" if metric == "acc" else f"clean_{metric}"]["conda"],
                                "mean corrupted": float(np.mean([cells[x] for x in CELLS])),
                                **{f"sev {s}": c[ck][f"sev{s}"] for s in SEVS}}
    return out


def holdout_summary(ds: str, fam: str, metric: str | None = None) -> dict | None:
    """Corruption hold-out (aggregate_holdout.py): loo / cross / loo_mean with seen, unseen, retained_gain.
    Skin sets: metric "auc" | "bal_acc" -> summary_<fam>_<metric>.json (2026-10-25)."""
    return loadj(RQ3_DIR / ds / "holdout" / (f"summary_{fam}_{metric}.json" if metric else f"summary_{fam}.json"))


def small_data(ds: str, fam: str) -> dict | None:
    """Small-data protocol (experiments/small_data_recovery/run.py): oracle, fewshot, restd_batch, label_shift."""
    return loadj(EXP / "small_data_recovery" / ds / f"{fam}.json")


PENDING_JOBS["small_data"] = "see experiments/small_data_recovery/slurm_jobs.txt"


def readout_closed(ds: str, fam: str) -> dict | None:
    """Share of RQ1c's readout-misalignment term each RQ3 method closes (2026-10-24):
    (mean_cells method_corrupted - mean_cells D_co) / mean_cells readout_misalignment, on the decomposition's
    metric (top-1, skin AUROC). D_co = the stock head (= RQ3 b0, checked equal)."""
    d, r = decomp(ds, fam), recovery(ds, fam)
    if d is None or r is None:
        return None
    pc = r["per_cell_auc"] if d.get("metric") == "auroc" else r["per_cell"]
    ro = float(np.mean([d["cells"][c]["readout_misalignment"] for c in CELLS]))
    dco = float(np.mean([d["cells"][c]["D_co"] for c in CELLS]))
    out = {"drop": float(np.mean([d["cells"][c]["drop"] for c in CELLS])), "readout term": ro,
           "encoder term": float(np.mean([d["cells"][c]["encoder_loss"] for c in CELLS]))}
    for m in pc:
        if m != "b0":
            out[m] = (float(np.mean([pc[m][c] for c in CELLS])) - dco) / ro
    return out


def intervention(ds: str, fam: str) -> dict | None:
    """GT concept intervention under corruption (R1-3, run_concept_intervention.py): cells[cell] =
    {stock, weight: [score per m], random: [...]}, m in `m` (weight order = by clean head weight)."""
    return loadj(fa_dir(ds) / fam / "intervention.json")


def ddi_scores() -> dict | None:
    """DDI natural-shift cell for the SkinCon models (experiments/ddi_natural_shift/score.py, R3-4)."""
    return loadj(EXP.parent / "data" / "ddi_natural_shift" / "scores.json")

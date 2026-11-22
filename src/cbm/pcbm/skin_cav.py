"""PCBM with dataset concept CAVs on the skin sets (added 2026-10-07, RQ1).

Concept data (author design 2026-10-07):
  derm7pt  the fork's `derm7pt_concept_loaders` label logic, verbatim: 8 concepts from the
           7-point criteria (BWV, RegularDG, IrregularDG, RegressionStructures,
           IrregularStreaks, RegularStreaks, AtypicalPigmentNetwork, TypicalPigmentNetwork);
           positives = value 1, negatives = value 0 (the opposite abnormal value, -1, is
           excluded); pool = official train + val cases.
  skincon  no upstream loader (fork README "TODO"); same style: the 22 dermatologist
           concepts with >= 50 images (SkinCon paper / Shin et al. ICML'23), positives =
           concept 1, negatives = concept 0, pool = our TRAIN split only.
Per concept: 2n positives + 2n negatives (n = 50, with replacement when short), first n of
each to fit, last n to validate — the fork's `learn_concept_bank` / `get_cavs` (linear SVC).
The fork writes one bank per C; we fit its C grid and keep the C with the best mean CAV val
accuracy (documented choice; the fork leaves C to the user).

Concept-count ablation (author 2026-10-13), config key `concept_set`:
  paired   the sets above (default; deployed models)
  all      skincon: all 48 SkinCon concepts (positives 2-1,000+ in train; < 100 -> sampled with replacement)
  values   derm7pt: PCBM's 8 + the 13 checklist values PCBM drops that have >= 1 train positive
           (pigmentation 3, regression subtypes 3, vascular 7; "localized regular" pigmentation has 0).
           Same label rule as the fork: 1 = the value, 0 = absent, -1 (excluded) = another value.
  mmL      both sets (2026-10-24): PCBM's multimodal bank on the LF-CBM LLM concept list of the
           dataset (config `mm_large_concept_file`; Derm7pt 293, SkinCon 1916), unit-norm CLIP
           text embeddings, intercepts 0 (pcbm.train._build_mm_bank, as the CUB/ImageNet mmL).
           No concept labels or SVMs; standardizer and head unchanged, so only the bank differs.

Deviations, same as the CUB `cav_attr` bank: embeddings are the cached clean CLIP z of the
same images (no image forward), and the head reads standardized projections (train
mean/std) so ReStd applies; the head itself is the fork's SGDClassifier elastic-net
(log loss, l1_ratio 0.99), lam picked on clean val AUROC.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from datasets.paths import EXPERIMENTS_DIR

from .core import load_emb_split, raw_acts_from_emb, save_bank, save_head, save_proj_stats, load_artifacts

SPLITS = {ds: EXPERIMENTS_DIR / f"{ds}_baseline" / "splits" for ds in ("skincon", "derm7pt")}
DERM_CONCEPTS = ["BWV", "RegularDG", "IrregularDG", "RegressionStructures", "IrregularStreaks",
                 "RegularStreaks", "AtypicalPigmentNetwork", "TypicalPigmentNetwork"]
# concept_set "values": checklist values PCBM drops, name -> (column, value); >= 1 train positive each
DERM_VALUE_EXTRA = {
    "PigmentationDiffuseIrregular": ("pigmentation", "diffuse irregular"),
    "PigmentationDiffuseRegular": ("pigmentation", "diffuse regular"),
    "PigmentationLocalizedIrregular": ("pigmentation", "localized irregular"),
    "RegressionBlueAreas": ("regression_structures", "blue areas"),
    "RegressionWhiteAreas": ("regression_structures", "white areas"),
    "RegressionCombinations": ("regression_structures", "combinations"),
    "VascularArborizing": ("vascular_structures", "arborizing"),
    "VascularComma": ("vascular_structures", "comma"),
    "VascularDotted": ("vascular_structures", "dotted"),
    "VascularHairpin": ("vascular_structures", "hairpin"),
    "VascularLinearIrregular": ("vascular_structures", "linear irregular"),
    "VascularWithinRegression": ("vascular_structures", "within regression"),
    "VascularWreath": ("vascular_structures", "wreath"),
}
SKINCON_BASE_COLS = {"image_id", "label", "three_partition_label", "fitzpatrick_scale"}


def _rows(ds: str, split: str) -> list[dict]:
    return list(csv.DictReader(open(SPLITS[ds] / f"{split}.tsv"), delimiter="\t"))


def derm7pt_labels(row: dict) -> dict:
    """Verbatim mapping of the fork's derm7pt_concept_loaders (1 pos, 0 neg, -1 excluded)."""
    pn, st, dg = row["pigment_network"], row["streaks"], row["dots_and_globules"]
    return {
        "TypicalPigmentNetwork": {"absent": 0, "typical": 1, "atypical": -1}[pn],
        "AtypicalPigmentNetwork": {"absent": 0, "typical": -1, "atypical": 1}[pn],
        "RegularStreaks": {"absent": 0, "regular": 1, "irregular": -1}[st],
        "IrregularStreaks": {"absent": 0, "regular": -1, "irregular": 1}[st],
        "RegressionStructures": 1 - int(row["regression_structures"] == "absent"),
        "RegularDG": {"absent": 0, "regular": 1, "irregular": -1}[dg],
        "IrregularDG": {"absent": 0, "regular": -1, "irregular": 1}[dg],
        "BWV": {"absent": 0, "present": 1}[row["blue_whitish_veil"]],
    }


def derm7pt_value_labels(row: dict) -> dict:
    """concept_set "values": the fork labels + the dropped values (1 value, 0 absent, -1 another value)."""
    out = derm7pt_labels(row)
    for name, (col, val) in DERM_VALUE_EXTRA.items():
        out[name] = 1 if row[col] == val else (0 if row[col] == "absent" else -1)
    return out


def concept_table(ds: str, splits, concept_set: str = "paired") -> tuple[list[str], list[str], np.ndarray]:
    """(image ids, concept names, labels [N, K] in {1, 0, -1}) over the given splits."""
    rows = [r for s in splits for r in _rows(ds, s)]
    if ds == "derm7pt":
        names = DERM_CONCEPTS + (list(DERM_VALUE_EXTRA) if concept_set == "values" else [])
        lab = [(derm7pt_value_labels if concept_set == "values" else derm7pt_labels)(r) for r in rows]
        return [r["image_id"] for r in rows], names, np.array([[d[c] for c in names] for d in lab])
    if concept_set == "all":   # every concept column of the split files, in file order
        names = [k for k in rows[0] if k not in SKINCON_BASE_COLS]
    else:
        names = (SPLITS[ds] / "concepts_ge50.txt").read_text().split("\n")[:-1]
    return [r["image_id"] for r in rows], names, np.array([[int(r[c]) for c in names] for r in rows])


def _emb(ds: str, splits):
    out = {}
    for s in splits:
        ids, X, _, _ = load_emb_split(ds, s)
        out.update(zip(ids, X.numpy()))
    return out


def build_bank(ds: str, seed: int, n: int, C_grid, concept_set: str = "paired"):
    """Fork get_cavs on cached z; returns (cavs, intercepts, norms, names, meta, best_C)."""
    from sklearn.svm import SVC

    splits = ("train", "val") if ds == "derm7pt" else ("train",)
    ids, names, lab = concept_table(ds, splits, concept_set)
    emb = _emb(ds, splits)
    X = np.stack([emb[i] for i in ids])
    rng = np.random.RandomState(seed)
    per_C = {C: [] for C in C_grid}
    for k, name in enumerate(names):
        pos_pool, neg_pool = np.flatnonzero(lab[:, k] == 1), np.flatnonzero(lab[:, k] == 0)
        pos = rng.choice(pos_pool, 2 * n, replace=len(pos_pool) < 2 * n)
        neg = rng.choice(neg_pool, 2 * n, replace=len(neg_pool) < 2 * n)
        X_tr, X_va = np.concatenate([X[pos[:n]], X[neg[:n]]]), np.concatenate([X[pos[n:]], X[neg[n:]]])
        y = np.concatenate([np.ones(n), np.zeros(n)])
        for C in C_grid:
            svm = SVC(C=C, kernel="linear").fit(X_tr, y)
            per_C[C].append({"concept": name, "coef": svm.coef_.astype(np.float32),
                             "intercept": float(svm.intercept_[0]), "norm": float(np.linalg.norm(svm.coef_)),
                             "train_acc": float(svm.score(X_tr, y)), "val_acc": float(svm.score(X_va, y)),
                             "n_pos_pool": int(len(pos_pool)), "n_neg_pool": int(len(neg_pool)),
                             "with_replacement": bool(len(pos_pool) < 2 * n or len(neg_pool) < 2 * n)})
    mean_val = {C: float(np.mean([m["val_acc"] for m in v])) for C, v in per_C.items()}
    best = max(C_grid, key=lambda C: (mean_val[C], -C))       # ties -> smaller C
    sel = per_C[best]
    meta = [{k: v for k, v in m.items() if k != "coef"} for m in sel]
    return (torch.tensor(np.concatenate([m["coef"] for m in sel])), torch.tensor([m["intercept"] for m in sel]),
            torch.tensor([m["norm"] for m in sel]), names, meta, best, mean_val)


def _auroc(scores_pos, y_pos):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y_pos, scores_pos))


def train(ds: str, seed: int, cfg: dict, model_dir: Path) -> dict:
    """Bank + standardizer + fork SGDClassifier head (lam on clean val AUROC); one seed."""
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import balanced_accuracy_score

    cs = cfg.get("concept_set", "paired")
    if cs == "mmL":
        from .train import _build_mm_bank
        cfile = EXPERIMENTS_DIR.parent / cfg["mm_large_concept_file"]
        concepts = [c.strip() for c in cfile.read_text().splitlines() if c.strip()]
        cavs, b, norms, names, cmeta = _build_mm_bank(concepts, cfg, "cuda" if torch.cuda.is_available() else "cpu")
        cavs, C = cavs.cpu(), None
        save_bank(model_dir, cavs, b, norms, names,
                  meta={"bank": "mmL", "dataset": ds, "concept_set": cs, "seed": seed,
                        "concept_source": cfg["mm_large_concept_file"], "concepts_sample": cmeta[:20]})
    else:
        cavs, b, norms, names, cmeta, C, mean_val = build_bank(ds, seed, int(cfg["n_samples"]), cfg["svm_C_grid"], cs)
        save_bank(model_dir, cavs, b, norms, names,
                  meta={"bank": "cav_dataset", "dataset": ds, "concept_set": cs, "seed": seed,
                        "n_samples": cfg["n_samples"], "svm_C": C,
                        "svm_C_mean_val_acc": {str(k): v for k, v in mean_val.items()}, "concepts": cmeta})
    art = load_artifacts(model_dir)
    split = {s: load_emb_split(ds, s) for s in ("train", "val", "test")}
    raw_tr = raw_acts_from_emb(split["train"][1], art)
    mu, sd = raw_tr.mean(0, keepdim=True), raw_tr.std(0, keepdim=True).clamp_min(1e-12)
    save_proj_stats(model_dir, mu, sd)
    A = {s: ((raw_acts_from_emb(v[1], art) - mu) / sd).numpy() for s, v in split.items()}
    Y = {s: v[2].numpy() for s, v in split.items()}
    pos = 0                                                  # class 0 = malignant / melanoma
    sweep = {}
    for lam in cfg["head"]["lam_grid"]:
        clf = SGDClassifier(random_state=seed, loss="log_loss", alpha=lam, l1_ratio=cfg["head"]["alpha"],
                            penalty="elasticnet", max_iter=10000).fit(A["train"], Y["train"])
        sweep[lam] = (_auroc(-clf.decision_function(A["val"]), Y["val"] == pos), clf)
    lam = max(sweep, key=lambda k: sweep[k][0])
    clf = sweep[lam][1]
    w = torch.tensor(clf.coef_[0], dtype=torch.float32)       # decision > 0 -> class 1
    W_g = torch.stack([torch.zeros_like(w), w])
    b_g = torch.tensor([0.0, float(clf.intercept_[0])])
    logits = lambda s: torch.tensor(A[s]) @ W_g.t() + b_g
    res = {"head": "sgd_elasticnet_fork", "alpha": cfg["head"]["alpha"], "lam": lam, "seed": seed,
           "val_auroc_by_lam": {str(k): v[0] for k, v in sweep.items()},
           "nnz": int((w.abs() > 0).sum()), "n_concepts": len(names), "svm_C": C}
    if cs != "mmL":
        res["cav_val_acc_mean"] = float(np.mean([m["val_acc"] for m in cmeta]))
        res["cav_val_acc_range"] = [float(min(m["val_acc"] for m in cmeta)), float(max(m["val_acc"] for m in cmeta))]
    for s in ("val", "test"):
        lg = logits(s)
        res[f"{s}_auroc"] = _auroc((lg[:, 0] - lg[:, 1]).numpy(), Y[s] == pos)
        res[f"{s}_bal_acc"] = float(balanced_accuracy_score(Y[s], lg.argmax(1).numpy()))
    save_head(model_dir, W_g, b_g, meta=res)
    return res

"""Best-matching concept per labelled attribute (Network Dissection style; added 2026-10-18).

For families whose concepts carry no attribute labels (DCBM, CFM, LF-CBM, SALF-CBM), each
attribute j is matched to the model concept with the highest clean ROC-AUC against j's labels;
the match is frozen and scored on the corrupted cells. Selection on clean data inflates the
clean level, so compare families by above-chance retention, not absolute AUC.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auc_matrix(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """[J, K] ROC-AUC of every concept k (scores [N, K]) against every binary label j (y [N, J]),
    via the rank-sum identity with average ranks for ties; NaN where label j is constant."""
    r = rankdata(scores, axis=0)
    y = y.astype(np.float64)
    npos = y.sum(0)
    nneg = len(y) - npos
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = (y.T @ r - (npos * (npos + 1) / 2)[:, None]) / (npos * nneg)[:, None]
    auc[(npos == 0) | (nneg == 0)] = np.nan
    return auc


def match_concepts(scores: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(matched concept index per attribute, -1 where unselectable; its selection AUC)."""
    auc = auc_matrix(scores, y)
    ok = ~np.isnan(auc).all(1)
    idx = np.full(len(auc), -1)
    idx[ok] = np.nanargmax(auc[ok], 1)
    sel = np.full(len(auc), np.nan)
    sel[ok] = auc[ok, idx[ok]]
    return idx, sel

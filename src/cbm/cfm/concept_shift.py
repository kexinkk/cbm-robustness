"""RQ2 part 1 on CFM: per-concept corruption shift d_k (04_CFM_completion step 2a).

Mirrors lfcbm/concept_shift.py: d_k = mean |a_k(corrupt) - a_k(clean)| over paired
test images, averaged over the (family, severity) grid, on the RAW concept vector
cfm_max (8192 SAE concepts, post-ReLU, spatial max). Also the sev-3-excluded twin
d_k^hold3 (no leakage into the sev-3 ablation eval).

Scaler independence: raw d_k and every ranking here use no head scaler. Unlike DCBM
cosines or LF-CBM's near-unit W_c rows, SAE activations are NOT cross-concept
comparable in scale (dead / rare concepts have d_k ≈ 0 simply because they are
rarely on). So two scale-normalized twins are recorded, both from the clean TEST
distribution (head-independent):
  d_k_rel = d_k / mean_clean(a_k)           (relative shift; eps = 1e-3·median)
  d_k_cz  = d_k / std_clean(a_k)            (clean-test z-units; same eps rule)
Rows also carry activation frequency (clean test / train), w_imp from the deployed
seed-0 head (|W| max over classes, on the head's standardized scale — scaler-
dependent, reference only), and concept names.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from cbm.feature_family import FEAT_ROOT

from .family import load_artifacts

CONCEPT_NAMES = Path("data/checkpoints/cfm/SAE/concept_names.txt")


def _load(path: Path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    return list(d["image_ids"]), d["cfm_max"]


def run(cfg: dict, exp_dir: Path) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = cfg["dataset"]
    root = FEAT_ROOT / ds
    ids, A = _load(root / "clean_test.pt")
    _, Atr = _load(root / "clean_train.pt")
    row_of = {i: k for k, i in enumerate(ids)}
    K = A.shape[1]
    from corruptions.corruption_eval import resolve_corruptions

    families = resolve_corruptions(cfg["corruption_set"])
    severities = list(cfg["severities"])
    grid_path = exp_dir / "shift_grids.npz"
    if grid_path.exists():
        g = np.load(grid_path)
        dk_grid = g["dk_grid"]
    else:
        dk_grid = np.full((K, len(families), len(severities)), np.nan, dtype=np.float32)
    bs = 4096
    for fi, fam in enumerate(families):
        for si, sev in enumerate(severities):
            if not np.isnan(dk_grid[0, fi, si]):
                continue
            cids, A_co = _load(root / "cells" / f"{fam}_s{sev}.pt")
            idx = torch.tensor([row_of[i] for i in cids], dtype=torch.long)
            s = torch.zeros(K, device=dev, dtype=torch.float64)
            for i in range(0, len(idx), bs):
                s += (A_co[i:i + bs].to(dev).float() - A[idx[i:i + bs]].to(dev).float()).abs().double().sum(0)
            dk_grid[:, fi, si] = (s / len(idx)).cpu().numpy()
            print(f"[dk] {fam}_s{sev} mean {float(dk_grid[:, fi, si].mean()):.5f}", flush=True)
        np.savez(grid_path, dk_grid=dk_grid, families=np.array(families), severities=np.array(severities))

    dk = np.nanmean(dk_grid, axis=(1, 2))
    hold = [si for si, s in enumerate(severities) if s != 3]
    dk_hold3 = np.nanmean(dk_grid[:, :, hold], axis=(1, 2))

    Af = A.float()
    mean_c = Af.mean(0).numpy()
    std_c = Af.std(0).numpy()
    freq_te = (Af > 0).float().mean(0).numpy()
    freq_tr = (Atr.float() > 0).float().mean(0).numpy()
    eps_m = 1e-3 * float(np.median(mean_c[mean_c > 0]))
    eps_s = 1e-3 * float(np.median(std_c[std_c > 0]))
    rel = lambda d: d / np.maximum(mean_c, eps_m)
    cz = lambda d: d / np.maximum(std_c, eps_s)

    head_dir = Path(cfg["head_dir"])
    if not head_dir.is_absolute():
        head_dir = exp_dir.parents[1] / head_dir
    art = load_artifacts(head_dir / "model_seed0")
    w_imp = art["W_g"].abs().max(0).values.numpy()
    names = CONCEPT_NAMES.read_text().splitlines() if CONCEPT_NAMES.exists() else []
    names = names if len(names) == K else [f"c{k}" for k in range(K)]

    import pandas as pd
    from scipy.stats import spearmanr

    df = pd.DataFrame({
        "concept_id": np.arange(K), "name": names,
        "d_k": dk, "d_k_hold3": dk_hold3,
        "d_k_rel": rel(dk), "d_k_rel_hold3": rel(dk_hold3),
        "d_k_cz": cz(dk), "d_k_cz_hold3": cz(dk_hold3),
        "mean_clean": mean_c, "std_clean": std_c,
        "freq_test": freq_te, "freq_train": freq_tr, "w_imp_seed0": w_imp,
    })
    df.to_csv(exp_dir / "concept_shift_table.csv", index=False)
    sp = lambda a, b: float(spearmanr(a, b).statistic)
    live = freq_te > 0
    summary = {
        "dataset": ds, "n_concepts": int(K), "n_dead_on_clean_test": int((~live).sum()),
        "dk_space": "raw cfm_max (post-ReLU SAE, spatial max); no head scaler",
        "dk_mean": float(dk.mean()),
        "dk_p90_over_p10_live": float(np.percentile(dk[live], 90) / max(np.percentile(dk[live], 10), 1e-12)),
        "spearman_dk_vs_hold3": sp(dk, dk_hold3),
        "spearman_dk_vs_mean_clean": sp(dk, mean_c),
        "spearman_dk_vs_freq_test": sp(dk, freq_te),
        "spearman_dk_rel_vs_freq_test": sp(rel(dk), freq_te),
        "spearman_dk_cz_vs_freq_test": sp(cz(dk), freq_te),
        "spearman_dk_vs_dk_rel": sp(dk, rel(dk)),
        "spearman_dk_vs_dk_cz": sp(dk, cz(dk)),
        "spearman_dk_vs_wimp_seed0": sp(dk, w_imp),
        "per_severity_dk_mean": {int(s): float(np.nanmean(dk_grid[:, :, si])) for si, s in enumerate(severities)},
        "head_dir": str(head_dir),
    }
    (exp_dir / "concept_shift_summary.json").write_text(json.dumps(summary, indent=2))
    print("[dk] summary", json.dumps(summary, indent=1))

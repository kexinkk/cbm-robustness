"""DCBM RQ2 on Derm7pt / SkinCon — per-concept d_k + capacity-matched prune-vs-random (CPU).

Mirror of experiments/cub_concept_shift_robust_set/run.py with the binary-task deltas
of :
  * K grid {8,16,32,64,full}  (head has only 2xK weights; thin capacity sweep);
  * primary metric = AUC (acc / balanced acc also stored);
  * refit pool = TRAIN, per-seed stratified 95 % subsample (seed variance; cf. CUB
    FIT_N=5200/5394); evaluation on the untouched full test split.

d_k (plain, author-confirmed 2026-09-20 on CUB):
    raw_k(z) = z.C_k^T/||C_k||^2 (pre-softmax);  d_k = mean over 10x5 cells of
    mean_x |raw_k(corrupt) - raw_k(clean)|, estimated on the full test grid.

Arms at identical dimension K: native (KMeans(K) on the full SAM2 crop pool),
dk (K lowest d_k, primary), rand0/1/2 (null band), geom (largest medoid min_side),
dkres_geom (d_k OLS-residualized on log2 min_side). Refit = StandardScaler +
sklearn L2 LogisticRegression(C=1) on softmax acts (same as CUB).
Scored: clean, sev-3 mean over the 10 corruptions (CUB convention), and mean over
all 50 cells.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from cbm.dcbm.bank import bank_crop_keys, centroids_from_segcrop, stack_segcrop_emb
from corruptions.corruption_eval import resolve_corruptions
from cbm.dcbm import skin
from datasets.paths import CHECKPOINT_DIR, EXPERIMENTS_DIR
from cbm.dcbm.persistence import load_cbm_artifacts

SEVS = [1, 2, 3, 4, 5]
SEV = 3
SEEDS = [0, 1, 2]
SIZES = [8, 16, 32, 64, "K"]
RANK_BY = ["dk", "rand0", "rand1", "rand2", "geom", "dkres_geom"]
FIT_FRAC = 0.95
MAX_ITER = 2000


def _split(ds, split, c2i=None):
    blob = torch.load(skin.emb_file(ds, split), map_location="cpu", weights_only=False)
    ids = sorted(blob)
    X = torch.stack([blob[i][0].float() for i in ids])
    c2i = c2i or {c: k for k, c in enumerate(sorted({blob[i][1] for i in ids}))}
    return ids, X, np.array([c2i[blob[i][1]] for i in ids]), c2i


def _m(clf, X, y) -> dict:
    p = clf.predict_proba(X)
    pred = p.argmax(1)
    return {"acc": float((pred == y).mean()),
            "bal_acc": float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)])),
            "auc": float(roc_auc_score(y, p[:, 1]))}


def run(ds: str) -> dict:
    ds = skin.check(ds)
    here = EXPERIMENTS_DIR / f"{ds}_concept_shift_robust_set"
    cache = here / "capacity_matched"
    cache.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    corrs = resolve_corruptions("combined")

    art = load_cbm_artifacts(CHECKPOINT_DIR / f"{ds}_baseline")
    C = art["centroids"].float()
    K = C.shape[0]
    te_ids, TE, TE_Y, c2i = _split(ds, "test")
    _, TR, TR_Y, _ = _split(ds, "train", c2i)
    pos = {i: k for k, i in enumerate(te_ids)}
    print(f"[{ds}] K={K} test={len(te_ids)} train={len(TR_Y)}", flush=True)

    # ---- d_k over all 50 cells ----
    cells = {}
    for c in corrs:
        for s in SEVS:
            b = torch.load(EXPERIMENTS_DIR / f"{ds}_c_propagation/corrupted_test/{c}_s{s}.pt",
                           map_location="cpu", weights_only=False)
            idx = np.array([pos[i] for i in b["image_ids"]])
            cells[(c, s)] = (b["clip_emb"].float(), TE_Y[idx], torch.as_tensor(idx))
    nsq = (C ** 2).sum(1)
    clean_raw = (TE @ C.t()) / nsq
    grid = np.zeros((K, len(corrs), len(SEVS)))
    for fi, c in enumerate(corrs):
        for si, s in enumerate(SEVS):
            z, _, idx = cells[(c, s)]
            grid[:, fi, si] = ((z @ C.t()) / nsq - clean_raw[idx]).abs().mean(0).numpy()
    dk = grid.mean(axis=(1, 2))
    np.savez_compressed(here / "shift_grids.npz", dk_grid=grid, dk=dk,
                        families=np.array(corrs), severities=np.array(SEVS))
    print(f"[dk] mean={dk.mean():.5f} p90/p10={np.percentile(dk,90)/np.percentile(dk,10):.3f}", flush=True)

    # ---- crop geometry of each deployed medoid ----
    blob = torch.load(skin.segcrop_file(ds), map_location="cpu", weights_only=False)
    keys = bank_crop_keys(blob, C)
    pool = stack_segcrop_emb(blob)
    del blob
    stats = {}
    for f in sorted((skin.SEG_DIR / "stats").glob(skin.stats_glob(ds))):
        stats.update(torch.load(f, map_location="cpu", weights_only=False))
    pat = re.compile(r"^(.*)_OUT_CROP_(\d+)_X_\.jpg$")
    ms, af = [], []
    for k in keys:
        m = pat.match(k)
        st = stats.get(m.group(1)) if m else None
        seg = st["segments"][int(m.group(2))] if st and int(m.group(2)) < len(st["segments"]) else None
        ms.append(min(seg[2], seg[3]) if seg else np.nan)
        af.append(seg[2] * seg[3] / (st["img_hw"][0] * st["img_hw"][1]) if seg and "img_hw" in st else np.nan)
    ms, af = np.asarray(ms, float), np.asarray(af, float)
    np.savez(here / "geom_frozen.npz", min_side=ms, area_frac=af, crop_keys=np.array(keys, dtype=object))

    ranks = {"dk": np.argsort(dk)}
    for r in range(3):
        ranks[f"rand{r}"] = np.random.default_rng(r).permutation(K)
    rho_geom = None
    if np.isfinite(ms).sum() > 2:
        ranks["geom"] = np.argsort(-np.where(np.isfinite(ms), ms, -np.inf), kind="stable")
        ls = np.log2(np.where(np.isfinite(ms) & (ms > 0), ms, np.nanmedian(ms)))
        A = np.c_[np.ones_like(ls), ls]
        coef, *_ = np.linalg.lstsq(A, dk, rcond=None)
        ranks["dkres_geom"] = np.argsort(dk - A @ coef)
        from scipy.stats import spearmanr
        rho_geom = float(spearmanr(dk, ms, nan_policy="omit").statistic)
    else:
        print("[geom] no SAM2 stats resolved -> geom arms skipped", flush=True)

    def acts(z, bank):
        return torch.softmax((z @ bank.t()) / (bank ** 2).sum(1), dim=1).numpy()

    def subsample(seed):
        rng = np.random.default_rng(seed)
        keep = np.concatenate([rng.choice(ix, int(round(FIT_FRAC * len(ix))), replace=False)
                               for c in np.unique(TR_Y) for ix in [np.where(TR_Y == c)[0]]])
        return TR[np.sort(keep)], TR_Y[np.sort(keep)]

    def native(k, seed):
        f = cache / f"native_K{k}_seed{seed}.pt"
        if f.exists():
            return torch.load(f).float()
        b = centroids_from_segcrop(pool, k, random_state=seed, n_init=3)
        torch.save(b, f)
        return b

    res_f = cache / "results.jsonl"
    done = {(r["rank"], r["K"], r["seed"]) for r in map(json.loads, res_f.read_text().splitlines())} \
        if res_f.exists() else set()
    sizes = [K if s == "K" else s for s in SIZES if s == "K" or s < K]
    for k in sizes:
        for seed in SEEDS:
            for arm in ["native"] + list(ranks):
                if (arm, int(k), seed) in done:
                    continue
                t0 = time.time()
                bank = native(k, seed) if arm == "native" else C[torch.as_tensor(np.sort(ranks[arm][:k]))]
                xe, ye = subsample(seed)
                xf = acts(xe, bank)
                sc = StandardScaler().fit(xf)
                clf = LogisticRegression(max_iter=MAX_ITER, C=1.0).fit(sc.transform(xf), ye)
                ev = lambda z, y: _m(clf, sc.transform(acts(z, bank)), y)
                cm = {cs: ev(z, y) for cs, (z, y, _) in cells.items()}
                rec = {"rank": arm, "K": int(k), "seed": seed, "fit_n": int(len(ye)), "fit_split": "train",
                       "clean": ev(TE, TE_Y),
                       "sev3": {m: float(np.mean([cm[(c, SEV)][m] for c in corrs])) for m in ("acc", "bal_acc", "auc")},
                       "all50": {m: float(np.mean([v[m] for v in cm.values()])) for m in ("acc", "bal_acc", "auc")},
                       "n_iter": int(np.max(clf.n_iter_)), "wall_s": round(time.time() - t0, 2)}
                with res_f.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(f"  K={k:>4} s={seed} {arm:<10} clean_auc={rec['clean']['auc']:.4f} "
                      f"sev3_auc={rec['sev3']['auc']:.4f} all50_auc={rec['all50']['auc']:.4f}", flush=True)

    rows = [json.loads(l) for l in res_f.read_text().splitlines()]
    df = pd.json_normalize(rows)
    df.to_csv(here / "ablation_capacity_matched.csv", index=False)
    agg = df.groupby(["rank", "K"]).agg(**{
        f"{w}_{m}_{st}": (f"{w}.{m}", st) for w in ("clean", "sev3", "all50")
        for m in ("auc", "bal_acc", "acc") for st in ("mean", "std")}).reset_index()
    margins = {}
    for k in sorted(df["K"].unique()):
        sub = agg[agg["K"] == k].set_index("rank")
        rnd = [f"rand{i}" for i in range(3)]
        mk = {}
        for w in ("sev3", "all50", "clean"):
            rv = [sub.loc[r, f"{w}_auc_mean"] for r in rnd]
            mk[f"dk_vs_random_{w}_auc_pp"] = float((sub.loc["dk", f"{w}_auc_mean"] - np.mean(rv)) * 100)
            mk[f"random_band_{w}_auc"] = [float(min(rv)), float(max(rv))]
            mk[f"dk_vs_native_{w}_auc_pp"] = float((sub.loc["dk", f"{w}_auc_mean"] - sub.loc["native", f"{w}_auc_mean"]) * 100)
        # per-seed paired dk-rand difference (seed variance of the margin)
        d = []
        for sd in SEEDS:
            q = df[(df.K == k) & (df.seed == sd)].set_index("rank")
            d.append(q.loc["dk", "sev3.auc"] - q.loc[rnd, "sev3.auc"].mean())
        mk["dk_vs_random_sev3_auc_pp_per_seed"] = [float(x * 100) for x in d]
        margins[int(k)] = mk
    out = {"method": "capacity_matched_A_native_vs_B_prune", "dataset": ds, "family": "dcbm",
           "checkpoint": f"{ds}_baseline", "K_max": int(K), "sizes": [int(s) for s in sizes],
           "seeds": SEEDS, "sev": SEV, "fit_split": "train", "fit_frac": FIT_FRAC,
           "eval_split": "test", "eval_n": len(te_ids), "primary_metric": "auc",
           "dk_ranking": "dk (plain, all 10x5 cells; no hold-out)", "n_cells": len(cells),
           "dk_stats": {"mean": float(dk.mean()), "p90_over_p10": float(np.percentile(dk, 90) / np.percentile(dk, 10)),
                        "spearman_dk_min_side": rho_geom,
                        "medoid_area_frac_median": float(np.nanmedian(af)) if np.isfinite(af).any() else None},
           "cells": agg.round(6).to_dict("records"), "margins": margins}
    (here / "ablation_capacity_matched_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(margins, indent=1))
    return out

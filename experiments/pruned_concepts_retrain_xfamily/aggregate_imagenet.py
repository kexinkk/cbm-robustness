#!/usr/bin/env python
"""Part 1: ImageNet LOCO transfer table from the existing retrain results (aggregation only).

Sources (read-only):
  DCBM   experiments/imagenet_pruned_bank_deployed_retrain/eval_results.jsonl (per_family = sev-3 acc)
  LF/PCBM experiments/imagenet_pruned_concepts_family_retrain/runs/<fam>/*.json (cells c_s3)
  deployed results/imagenet/deployed/<fam>.json (clean / per-cell accuracy of the deployed head)
d_k rankings for Spearman: test-pool all-cell table, disjoint-pool all-cell table, disjoint-pool grids.
No per-image predictions are stored, so uncertainty = seed std (3 seeds). Version 1, 2026-10-30.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CORRS = ["fog", "gaussian_noise", "motion_blur", "patch_masking", "salt_and_pepper",
         "jpeg_compression", "row_column_dropout", "random_pixel_dropout",
         "sparse_random_occlusion", "structured_pixel_dropout"]
FAMS = {  # name: (LOCO K, deployed json, dk table, disjoint prefix)
    "dcbm": (200, "dcbm", EXP / "imagenet_concept_shift_robust_set/concept_shift_table.csv", "dcbm"),
    "lfcbm": (400, "lfcbm", EXP / "imagenet_lfcbm_genericity/concept_shift_table.csv", "lfcbm"),
    "pcbm_mmL": (3600, "pcbm", EXP / "imagenet_pcbm_genericity/mmL_concept_shift_table.csv", "pcbm_mmL"),
}
DISJ = EXP / "imagenet_dk_disjoint_pool"


def load_runs(fam: str) -> dict[tuple[str, int], dict]:
    """(arm, seed) -> {'clean': x, c: sev-3 acc}."""
    out = {}
    if fam == "dcbm":
        for l in open(EXP / "imagenet_pruned_bank_deployed_retrain/eval_results.jsonl"):
            r = json.loads(l)
            out[(r["arm"], r["seed"])] = {"clean": r["clean"], **r["per_family"]}
    else:
        for p in (EXP / "imagenet_pruned_concepts_family_retrain/runs" / fam).glob("*.json"):
            r = json.loads(p.read_text())
            out[(r["arm"], r["seed"])] = {"clean": r["clean"],
                                          **{c: r["cells"][f"{c}_s3"] for c in CORRS}}
    return out


def deployed(fam_json: str) -> dict:
    d = json.loads((HERE / "results" / "imagenet" / "deployed" / f"{fam_json}.json").read_text())
    return {"clean": d["clean"]["b0"], **{c: d["per_cell"]["b0"][f"{c}_s3"] for c in CORRS}}


def arm_stats(runs, arm, key):
    v = [runs[(arm, s)][key] for s in range(3) if (arm, s) in runs]
    return (100 * np.mean(v), 100 * np.std(v, ddof=1) if len(v) > 1 else float("nan"), len(v)) if v else (np.nan, np.nan, 0)


def rankings(fam: str, dk_table: Path, disj: str):
    dk = pd.read_csv(dk_table).sort_values("concept_id")["d_k"].values
    dkd = pd.read_csv(DISJ / f"{disj}_concept_shift_table.csv").sort_values("concept_id")["d_k"].values
    z = np.load(DISJ / f"{disj}_shift_grids.npz")
    fams = [str(f) for f in z["families"]]
    loco = {c: np.nanmean(z["dk_grid"][:, [i for i, f in enumerate(fams) if f != c], :], axis=(1, 2))
            for c in CORRS}
    return dk, dkd, loco


def topk_overlap(a, b, K):
    return len(set(np.argsort(a)[:K]) & set(np.argsort(b)[:K])) / K


def main():
    rows, rank_rows, summ = [], [], {}
    for fam, (K, fj, dkt, disj) in FAMS.items():
        runs, dep = load_runs(fam), deployed(fj)
        dk, dkd, loco = rankings(fam, dkt, disj)
        for c in CORRS:
            r = {"family": fam, "K": K, "corruption": c,
                 "deployed": 100 * dep[c], "deployed_clean": 100 * dep["clean"]}
            for name, arm in [("full_retrain", "full"), ("loco", f"loco_{c}_{K}"),
                              ("dk_allcell_test", f"dk{K}"), ("dkd_allcell_disjoint", f"dkd{K}"),
                              ("rand", f"rand{K}")]:
                m, s, n = arm_stats(runs, arm, c)
                cm, _, _ = arm_stats(runs, arm, "clean")
                r[name], r[name + "_std"], r[name + "_n"] = m, s, n
                r[name + "_clean"] = cm
                r[name + "_loss"] = cm - m          # loss on unseen = clean - acc_c (own head)
            r["deployed_loss"] = r["deployed_clean"] - r["deployed"]
            r["loco_minus_deployed"] = r["loco"] - r["deployed"]
            r["loco_minus_rand"] = r["loco"] - r["rand"]
            r["loco_minus_dkd"] = r["loco"] - r["dkd_allcell_disjoint"]   # same pool: what leakage was worth
            r["loco_minus_dk"] = r["loco"] - r["dk_allcell_test"]         # test pool: leakage + pool shift
            r["lossdiff_loco_vs_deployed"] = r["loco_loss"] - r["deployed_loss"]
            r["lossdiff_loco_vs_rand"] = r["loco_loss"] - r["rand_loss"]
            r["lossdiff_loco_vs_dkd"] = r["loco_loss"] - r["dkd_allcell_disjoint_loss"]
            rows.append(r)
            rank_rows.append({"family": fam, "corruption": c, "K": K,
                              "rho_loco_vs_dkd": spearmanr(loco[c], dkd)[0],
                              "rho_loco_vs_dk": spearmanr(loco[c], dk)[0],
                              "overlapK_loco_vs_dkd": topk_overlap(loco[c], dkd, K),
                              "overlapK_loco_vs_dk": topk_overlap(loco[c], dk, K)})
        summ[fam] = {"K": K, "rho_dkd_vs_dk": float(spearmanr(dkd, dk)[0]),
                     "overlapK_dkd_vs_dk": topk_overlap(dkd, dk, K)}
    df, rk = pd.DataFrame(rows), pd.DataFrame(rank_rows)
    out = HERE / "results/imagenet"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "loco_transfer_per_corruption.csv", index=False)
    rk.to_csv(out / "loco_rank_agreement.csv", index=False)
    cols = ["deployed", "full_retrain", "loco", "dk_allcell_test", "dkd_allcell_disjoint", "rand",
            "deployed_loss", "full_retrain_loss", "loco_loss", "dk_allcell_test_loss",
            "dkd_allcell_disjoint_loss", "rand_loss",
            "loco_minus_deployed", "loco_minus_rand", "loco_minus_dkd", "loco_minus_dk",
            "lossdiff_loco_vs_deployed", "lossdiff_loco_vs_rand", "lossdiff_loco_vs_dkd",
            "loco_clean", "dkd_allcell_disjoint_clean", "rand_clean", "deployed_clean", "full_retrain_clean"]
    mean = df.groupby("family")[cols].mean()
    wins = df.groupby("family").agg(loco_gt_deployed=("loco_minus_deployed", lambda x: int((x > 0).sum())),
                                    loco_gt_rand=("loco_minus_rand", lambda x: int((x > 0).sum())),
                                    loco_ge_dkd=("loco_minus_dkd", lambda x: int((x >= 0).sum())),
                                    loss_loco_lt_deployed=("lossdiff_loco_vs_deployed", lambda x: int((x < 0).sum())),
                                    loss_loco_lt_rand=("lossdiff_loco_vs_rand", lambda x: int((x < 0).sum())))
    # seed std of the 10-corruption mean (seeds paired across corruptions)
    seedstd = {}
    for fam, (K, *_r) in FAMS.items():
        runs = load_runs(fam)
        per_seed = {a: [] for a in ("loco", "dkd", "rand", "dk")}
        for s in range(3):
            per_seed["loco"].append(np.mean([runs[(f"loco_{c}_{K}", s)][c] for c in CORRS]))
            per_seed["dkd"].append(np.mean([runs[(f"dkd{K}", s)][c] for c in CORRS]))
            per_seed["rand"].append(np.mean([runs[(f"rand{K}", s)][c] for c in CORRS]))
            per_seed["dk"].append(np.mean([runs[(f"dk{K}", s)][c] for c in CORRS]))
        seedstd[fam] = {a: float(100 * np.std(v, ddof=1)) for a, v in per_seed.items()}
        seedstd[fam]["loco_minus_rand"] = float(100 * np.std(np.subtract(per_seed["loco"], per_seed["rand"]), ddof=1))
        seedstd[fam]["loco_minus_dkd"] = float(100 * np.std(np.subtract(per_seed["loco"], per_seed["dkd"]), ddof=1))
    rkm = rk.groupby("family")[["rho_loco_vs_dkd", "rho_loco_vs_dk", "overlapK_loco_vs_dkd",
                                "overlapK_loco_vs_dk"]].agg(["mean", "min"])
    res = {"mean_over_10": mean.round(3).to_dict("index"), "wins_of_10": wins.to_dict("index"),
           "seed_std_of_mean": seedstd, "rank_agreement_mean_min": {f: {f"{a}_{b}": float(v) for (a, b), v in r.items()} for f, r in rkm.iterrows()},
           "dkd_vs_dk": summ}
    (out / "loco_transfer_summary.json").write_text(json.dumps(res, indent=1))
    pd.set_option("display.width", 250)
    print(mean.round(2).T.to_string()); print(wins.to_string()); print(json.dumps(seedstd, indent=0))
    print(rkm.round(3).to_string()); print(summ)
    print(df[["family", "corruption", "deployed", "loco", "dkd_allcell_disjoint", "dk_allcell_test", "rand",
              "loco_minus_deployed", "loco_minus_rand", "loco_minus_dkd"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

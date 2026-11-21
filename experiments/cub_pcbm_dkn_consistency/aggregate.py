#!/usr/bin/env python
"""Aggregate every CUB PCBM number the paper needs under d~_k (dkn), through the existing aggregators.

No table arithmetic of its own: each block calls the aggregator that produced the d_k version, on a view of
the runs in which the d~_k arms carry the d_k names (dkn<K> -> dk<K>, dknd<K> -> dkd<K>, locon_<c>_<K> ->
loco_<c>_<K>; the d_k arms are dropped from that view). Random and full-set arms are ranking-independent
and enter both views unchanged.
  A  aggregate_six.transfer (LOCO transfer; wins, CIs) + aggregate_dkn.loco (LOCO - test-split CI)
  B  cub_pruned_head_protocols/aggregate.py e18 / e19 (zero-out, L2 C = 1, L2 C rule (a), retrain, retrain tuned)
  C  aggregate_e22.compact (sev-3 F, L_E, clean top-5 overlap with the deployed explanation)
  X  rho(d_k, sigma_k) for ImageNet PCBM-mmL (cached grids + cached test embeddings)
Each block also reruns the d_k view and checks it against the stored d_k numbers (reproduction).
Writes summary.json and summary.md here. Version 1, 2026-11-11.

    python experiments/cub_pcbm_dkn_consistency/aggregate.py        # cpu_il (bootstrap + one 50k x 512 matmul)
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRX = REPO / "experiments" / "pruned_concepts_retrain_xfamily"
PROTO = REPO / "experiments" / "cub_pruned_head_protocols"
IMN = REPO / "experiments" / "imagenet_pcbm_genericity"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(PRX))
import aggregate_six as A  # noqa: E402
import aggregate_dkn as AD  # noqa: E402
import aggregate_e22 as G  # noqa: E402

FAM, KSTAR, LOCO_KS = "pcbm", 84, [14, 28, 56, 84]   # 14 / 56 added 2026-11-11 (App E rows)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rename_dkn(arm):
    """d~_k arm -> the d_k name the aggregators expect; None = drop (a d_k arm)."""
    if re.fullmatch(r"(dk|dkd)\d+", arm) or re.fullmatch(r"loco_.+_\d+", arm):
        return None
    arm = re.sub(r"^locon_", "loco_", arm)
    arm = re.sub(r"^dknd(\d+)$", r"dkd\1", arm)
    return re.sub(r"^dkn(\d+)$", r"dk\1", arm)


def to_locon(arm):
    """d_k arm -> the d~_k name aggregate_dkn.loco expects (to get LOCO - test-split for the d_k rows)."""
    if re.fullmatch(r"(dkn|dknd)\d+", arm) or arm.startswith("locon_"):
        return None
    arm = re.sub(r"^loco_", "locon_", arm)
    arm = re.sub(r"^dkd(\d+)$", r"dknd\1", arm)
    return re.sub(r"^dk(\d+)$", r"dkn\1", arm)


def view(D, fn):
    runs = {}
    for (a, s), v in D["runs"].items():
        b = fn(a)
        if b is not None:
            runs[(b, s)] = v
    return {**D, "runs": runs}


def r2(x):
    return None if x is None else (round(float(x), 2) if not isinstance(x, list) else [round(float(v), 2) for v in x])


# ------------------------------------------------------------------ A
def block_a():
    D = A.local("cub", FAM)
    out = {"K": {}}
    stored = pd.read_csv(PRX / "results/six_family/transfer.csv")
    stored = stored[(stored.dataset == "cub") & (stored.family == "PCBM")].set_index("K")
    dk_rows = A.transfer("cub", FAM, {**D, "loco_ks": LOCO_KS})
    # aggregate_dkn.loco scores the last loco_ks (= 2) entries of ks, so one call per K
    dk_lt = [x for K in LOCO_KS for x in AD.loco("cub", FAM, {**view(D, to_locon), "ks": [K]})]  # locon_minus_dkn = loco - dk here
    dkn_rows = A.transfer("cub", FAM, {**view(D, rename_dkn), "loco_ks": LOCO_KS})
    dkn_lt = [x for K in LOCO_KS for x in AD.loco("cub", FAM, {**D, "ks": [K]})]
    repro = {}
    for r in dk_rows:
        s = stored.loc[r["K"]]
        repro[r["K"]] = max(abs(r[c] - s[c]) for c in ("deployed", "dk", "loco", "dkd", "rand", "loco_minus_deployed"))
    for tag, rows, lt in (("dk", dk_rows, dk_lt), ("dkn", dkn_rows, dkn_lt)):
        for r in rows:
            K = r["K"]
            [l] = [x for x in lt if x["K"] == K]
            assert abs(l["locon"] - r["loco"]) < 1e-6 and abs(l["deployed"] - r["deployed"]) < 1e-6
            out["K"].setdefault(str(K), {})[tag] = {
                "deployed": r["deployed"], "test_split": r["dk"], "loco": r["loco"], "disjoint": r["dkd"],
                "random": r["rand"], "full": r["full"],
                "loco_minus_deployed": r["loco_minus_deployed"], "loco_minus_deployed_ci": r["loco_minus_deployed_ci"],
                "wins_of10": r["loco_gt_deployed_of10"], "loco_gt_rand_of10": r["loco_gt_rand_of10"],
                "loco_minus_random": r["loco_minus_rand"], "loco_minus_random_ci": r["loco_minus_rand_ci"],
                "loco_minus_disjoint": r["loco_minus_dkd"], "loco_minus_disjoint_ci": r["loco_minus_dkd_ci"],
                "loco_minus_test_split": l["locon_minus_dkn"], "loco_minus_test_split_ci": l["locon_minus_dkn_ci"],
                "seeds": r["loco_seeds"]}
    out["dk_reproduces_transfer_csv_max_abs_pp"] = {str(k): v for k, v in repro.items()}
    return out


# ------------------------------------------------------------------ B
def block_b():
    P = load("proto_agg", PROTO / "aggregate.py")
    P.CFG["families"] = {FAM: {**P.CFG["families"][FAM], "ks": [KSTAR]}}
    md_dk, o_dk, o_dk19 = [], {}, {}
    P.e18(FAM, md_dk, o_dk)
    P.e19(FAM, md_dk, o_dk19)
    stored = json.loads((PROTO / "summary.json").read_text())
    s18 = stored["E18"][FAM]["K"][str(KSTAR)]
    repro = max(abs(a - b) for p in s18 for arm in ("dk", "rand", "full")
                if s18[p][arm] is not None for a, b in zip(s18[p][arm], o_dk[FAM]["K"][str(KSTAR)][p][arm]))
    o19_dk = copy.deepcopy(o_dk19[FAM])
    lo, lr = P.load_dir, P.runc_rows

    def ren(df):
        if not len(df):
            return df
        df = df[~df.arm.str.fullmatch(r"dk\d+")].copy()
        df["arm"] = df.arm.str.replace(r"^dkn(\d+)$", r"dk\1", regex=True)
        return df
    P.load_dir = lambda d, extra=None: ren(lo(d, extra))
    P.runc_rows = lambda fam: ren(lr(fam))
    md, o18, o19 = [], {}, {}
    rec18 = P.e18(FAM, md, o18)
    md18_end = len(md)
    rec19 = P.e19(FAM, md, o19)
    P.load_dir, P.runc_rows = lo, lr
    dep = tuple(P.CFG["deployed"][FAM])

    def deltas(full, d, r):
        sub = lambda a, b: None if a is None or b is None else [a[0] - b[0], a[1] - b[1]]  # noqa: E731
        return {"full": full, "dkn": d, "random": r, "full_minus_deployed": sub(full, dep),
                "dkn_minus_deployed": sub(d, dep), "dkn_minus_full": sub(d, full), "dkn_minus_random": sub(d, r)}
    R = rec18["K"][str(KSTAR)]
    prot = {"deployed": list(dep)}
    for name, key in (("zero_out", "zero-out"), ("l2_C1", "L2 refit, C = 1"), ("l2_tuned_C_rule_a", "L2 refit, C (a)"),
                      ("l2_tuned_C_rule_b", "L2 refit, C (b)"), ("retrain_model_recipe", "retrain (family recipe)")):
        x = R[key]
        prot[name] = {**deltas(x["full"], x["dk"], x["rand"]), "C_dkn": x["C_dk"], "C_random": x["C_rand"]}
    prot["l2_tuned_C_rule_a"]["C_full"] = rec18["chosen_C"]["full"]["a"]
    prot["l2_tuned_C_rule_b"]["C_full"] = rec18["chosen_C"]["full"]["b"]
    # retrain at the rule-(a) strength of each arm (E19), as the App E "retrain, tuned strength" row
    tab = pd.DataFrame(rec19["table"])
    ch = rec19["chosen"]
    at = lambda arm: tab[(tab.arm == arm) & np.isclose(tab.mult, ch[arm]["a"])].iloc[0]  # noqa: E731
    f_, d_, r_ = at("full"), at(f"dk{KSTAR}"), at(f"rand{KSTAR}")
    prot["retrain_tuned_strength_rule_a"] = {
        **deltas([f_.clean, f_.corrupt_sev3], [d_.clean, d_.corrupt_sev3], [r_.clean, r_.corrupt_sev3]),
        "mult_full": ch["full"]["a"], "mult_dkn": ch[f"dk{KSTAR}"]["a"], "mult_random": ch[f"rand{KSTAR}"]["a"],
        "mult_rule_b": {k: v["b"] for k, v in ch.items()}}
    prot["e19_x1_rerun_vs_runC_max_pp"] = rec19["x1_vs_runC_max_pp"]
    prot["e19_strength_table_dkn"] = [r for r in rec19["table"] if r["arm"] == f"dk{KSTAR}"]
    prot["l2_selection_note"] = "C rule (a) = argmax sev-3 accuracy on the corrupted hold 10 % of CUB train (never test)"
    prot["dk_view_reproduces_stored_E18_max_abs_pp"] = repro
    prot["dk_view_E19_chosen"] = o19_dk.get("chosen")
    md = [line.replace("| d_k |", "| d~_k |").replace("d_k −", "d~_k −").replace("d_k K=", "d~_k K=") for line in md]
    return prot, md[:md18_end], md[md18_end:]


# ------------------------------------------------------------------ C
def block_c():
    G.RES = HERE / "results" / "e22"
    dep_path = lambda fam, k: G.DEP / f"{fam}_explanation_detail.json"  # noqa: E731
    md = G.compact(f"CUB PCBM, K = {KSTAR}, d~_k head (dkn84 seed 0) and random draw 0, top-5", [(FAM, KSTAR)],
                   "cub", 5, dep_path)
    dep = json.loads(dep_path(FAM, 5).read_text())
    dkn = json.loads((G.RES / "cub" / FAM / f"explanation_detail_K{KSTAR}_seed0.json").read_text())
    rnd = json.loads((G.RES / "cub" / FAM / f"explanation_detail_randK{KSTAR}_seed0.json").read_text())
    old = json.loads((PRX / "results/cub" / FAM / f"explanation_detail_K{KSTAR}_seed0.json").read_text())
    assert dkn["arm"] == f"dkn{KSTAR}" and old["arm"] == f"dk{KSTAR}" and rnd["arm"] == f"rand{KSTAR}"
    v = lambda d, k: 100 * d["per_severity"]["sev3"][k]  # noqa: E731
    out = {"n_pop": {"deployed": dep["n_pop"], "dkn": dkn["n_pop"], "random": rnd["n_pop"], "dk": old["n_pop"]},
           "F_sev3": {"deployed": v(dep, "flip_rate"), "dkn": v(dkn, "flip_rate"), "random": v(rnd, "flip_rate"),
                      "dk": v(old, "flip_rate")},
           "L_E_sev3": {n: 100 - v(d, "shown_jaccard") for n, d in
                        (("deployed", dep), ("dkn", dkn), ("random", rnd), ("dk", old))},
           "clean_overlap_with_deployed_top5": {
               "dkn": {k: dkn["clean"][k] for k in ("dep_share", "dep_share_renorm", "dep_jaccard_restricted")},
               "dk": {k: old["clean"][k] for k in ("dep_share", "dep_share_renorm", "dep_jaccard_restricted")},
               "random": {k: rnd["clean"][k] for k in ("dep_share", "dep_share_renorm", "dep_jaccard_restricted")}},
           "head_clean_check": dkn["clean_check"], "head_file": dkn["head_file"], "slurm_job": dkn.get("slurm_job"),
           "overlap_dkn_dk_keep": len(set(dkn["keep_ids"]) & set(old["keep_ids"])) / KSTAR}
    return out, md


# ------------------------------------------------------------------ X
def block_x():
    import torch
    from cbm.pcbm.core import load_artifacts, load_emb_split, raw_acts_from_emb
    z = np.load(IMN / "mmL_shift_grids.npz")
    dk = np.nanmean(z["dk_grid"], axis=(1, 2))
    tab = pd.read_csv(IMN / "mmL_concept_shift_table.csv")
    assert np.allclose(tab["d_k"].values, dk, atol=1e-6)
    art = load_artifacts(IMN / "model_mmL", device="cpu")
    _, X, _, _ = load_emb_split("imagenet", "test")
    with torch.no_grad():
        a = torch.cat([raw_acts_from_emb(X[i:i + 8192], art).double() for i in range(0, len(X), 8192)])
    std_te = a.std(0).numpy()
    nrm = art["cavs"].norm(dim=1).numpy()
    rho = lambda x, y: float(spearmanr(x, y)[0])  # noqa: E731
    return {"model_dir": str(IMN / "model_mmL"), "K": int(len(dk)), "n_test": int(len(X)),
            "rho_dk_sigma_proj_std": rho(dk, z["sigma"]), "rho_dk_sigma_clean_test_std": rho(dk, std_te),
            "rho_dkn_dk_clean_test_std": rho(dk / std_te, dk), "rho_dkn_dk_proj_std": rho(tab["d_k_std"].values, dk),
            "rho_clean_test_std_vs_proj_std": rho(std_te, z["sigma"]),
            "cav_norm_min_max": [float(nrm.min()), float(nrm.max())],
            "sigma_clean_test_cv": float(std_te.std() / std_te.mean()),
            "note": "sigma = clean std of the raw activation z.c/||c||^2 the d_k table is measured on; "
                    "proj_std = deployed train-set std (pcbm/concept_shift.py writes it as sigma)"}


def main():
    sha = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    a = block_a()
    b, md18, md19 = block_b()
    c, mdc = block_c()
    x = block_x()
    s = {"git_sha": sha, "aggregate_slurm_job": os.environ.get("SLURM_JOB_ID"),
         "A_loco_transfer": a, "B_protocols_K84": b, "C_explanation_K84": c, "X_imagenet_pcbm_rho": x}
    jobs = HERE / "slurm_jobs.txt"
    s["slurm_jobs"] = jobs.read_text().splitlines() if jobs.exists() else []
    (HERE / "summary.json").write_text(json.dumps(s, indent=1, default=float))
    md = ["# CUB PCBM under d~_k: machine tables", "",
          "Generated by aggregate.py (reading + compact tables in summary.md above this line are hand-written).", "",
          "## A. LOCO transfer (aggregate_six.transfer on the d~_k view; d_k view rerun for reproduction)", "",
          "| ranking | K | deployed | test-split | LOCO | disjoint | random | LOCO − deployed [CI] | wins | LOCO − random [CI] | LOCO − disjoint [CI] | LOCO − test-split [CI] |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for K in map(str, LOCO_KS):
        for t in ("dk", "dkn"):
            r = a["K"][K][t]
            ci = lambda k: f"{r[k]:+.2f} [{r[k + '_ci'][0]:+.2f}, {r[k + '_ci'][1]:+.2f}]"  # noqa: E731
            md.append(f"| {'d_k' if t == 'dk' else 'd~_k'} | {K} | {r['deployed']:.2f} | {r['test_split']:.2f} | "
                      f"{r['loco']:.2f} | {r['disjoint']:.2f} | {r['random']:.2f} | {ci('loco_minus_deployed')} | "
                      f"{r['wins_of10']}/10 | {ci('loco_minus_random')} | {ci('loco_minus_disjoint')} | "
                      f"{ci('loco_minus_test_split')} |")
    md += ["", f"d_k view vs six_family/transfer.csv, max |diff| pp: {a['dk_reproduces_transfer_csv_max_abs_pp']}", "",
           "## B. Head protocols at K = 84 (cub_pruned_head_protocols e18 / e19 on the d~_k view)", ""]
    md += md18 + ["### E19 strength sweep, d~_k view", ""] + md19
    md += ["", f"d_k view vs stored E18 summary.json, max |diff| pp: {b['dk_view_reproduces_stored_E18_max_abs_pp']:.4f}", "",
           "## C. Explanation loss (aggregate_e22.compact)", ""] + mdc
    md += ["", "## X. ImageNet PCBM-mmL rank correlations", "", "```", json.dumps(x, indent=1), "```"]
    (HERE / "summary_tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

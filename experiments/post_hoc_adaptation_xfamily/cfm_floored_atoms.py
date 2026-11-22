#!/usr/bin/env python
"""Do the floored CFM atoms carry ReStd's recovery?

CFM Derm7pt / SkinCon, the deployed artifacts and forward of run_recovery_xfamily.py: deployed standardization
= core.std_acts_from_emb, ReStd = run_recovery_xfamily.restandardize, scores = ch7_diagnostics._score_std.
Cached features, CPU, no fit.

Atom sets
  F   floored: deployed clean sigma (proj_std.pt) equal to the 1e-6 epsilon of the CFM baseline scaler
      (experiments/cfm_baseline/run_cfm_heads.py l.128: sigma = std_train + 1e-6, so std_train = 0). L = the rest.
  C3  supplementary: Package C exclusion (deployed sigma <= 1e-5 or cell sigma <= 1e-5), union over the ten
      severity-3 cells. Reading rules use F only.
Variants per set S: (a) deployed; (b) ReStd all; (c) ReStd on L, deployed on S; (d) ReStd on S, deployed on L;
(e) deployed, S zeroed after standardization; (f) ReStd, S zeroed. Each scored on the clean test split
(ReStd with the clean test set's own statistics, as recovery/<ds>/cfm.json) and on every cell.
Shift: E|c~co - c~cl| per atom over the paired images, mean over the atoms of all / L / S, under the deployed
statistics and under ReStd (cell's own vs clean test's own), as std_shift_deployed / std_shift_own of Package D.

    python cfm_floored_atoms.py --ds derm7pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

import run_recovery_xfamily as R
import ch7_diagnostics as D

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FAM = "cfm"
VARIANTS = ("a", "b", "c", "d", "e", "f")
VDEF = {"a": "deployed", "b": "ReStd, all atoms", "c": "ReStd on L, S keeps deployed mu/sigma",
        "d": "ReStd on S, L keeps deployed mu/sigma", "e": "deployed, S zeroed after standardization",
        "f": "ReStd, S zeroed after standardization"}
SEVS = (1, 2, 3, 4, 5)
TOL_AUC = 1e-3


def variants(dep, rs, mask):
    m = mask.unsqueeze(0)
    return {"a": dep, "b": rs, "c": torch.where(m, dep, rs), "d": torch.where(m, rs, dep),
            "e": dep.masked_fill(m, 0.0), "f": rs.masked_fill(m, 0.0)}


def set_mean(v, mask):
    return float(v[mask].mean()) if mask.any() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=("derm7pt", "skincon"))
    args = ap.parse_args()
    ds = args.ds
    out = HERE / "recovery" / ds / "cfm_floored_atoms.json"
    if out.exists() and out.stat().st_size > 0:
        print(f"[skip] {out} exists"); return
    t0 = time.time()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    fam_cfg = cfg["families"][FAM]
    core = R.load_core(fam_cfg["module"])
    fds = fam_cfg[ds].get("feat_ds", ds)
    model_dir = R._model_dir(fam_cfg, ds, fam_cfg[ds].get("model", ""))
    art = core.load_artifacts(model_dir, device="cpu")
    K = R._bank_K(art)
    corrs = R.resolve_corruptions(cfg["corruption_set"])
    dev, ev, _, X_te, row_te, y_te, binary = D._setup(cfg, ds, fds, core, art)
    assert binary and dev == "cpu", (binary, dev)

    # --- the floored set F from the deployed scaler ------------------------------------------------
    mu = art["proj_mean"].float().reshape(-1)
    sd = art["proj_std"].float().reshape(-1)
    floor = torch.tensor(D.EPS, dtype=sd.dtype)
    F = sd <= floor
    assert bool((sd[F] == floor).all()), "atoms below the floor value"
    nF = int(F.sum())
    floor_info = {"vector": f"{model_dir.relative_to(REPO)}/proj_std.pt (art['proj_std'], [{K}])",
                  "rule": "proj_std == float32(1e-6) (sigma = std_train + 1e-6, run_cfm_heads.py l.128, so "
                          "std_train = 0)", "floor_value": float(floor), "n_F": nF, "n_L": K - nF,
                  "sigma_min_L": float(sd[~F].min()), "n_sigma_le_1e-5": int((sd <= D.SIGMA_LIVE).sum()),
                  "proj_mean_abs_max_on_F": float(mu[F].abs().max()) if nF else None}
    print(f"[F] {floor_info}", flush=True)

    dep_cl = core.std_acts_from_emb(X_te, art)
    rs_cl = R.restandardize(X_te, art, core)
    raw_cl = core.raw_acts_from_emb(X_te, art)
    sd_cl_test = D._restd_stats(raw_cl)[1][0]
    clean_excl = (sd <= D.SIGMA_LIVE) | (sd_cl_test <= D.SIGMA_LIVE)
    F_active_clean = float((raw_cl[:, F] > 0).float().mean()) if nF else None

    # --- pass 1: Package C exclusions on the severity-3 cells (C3 = union) -------------------------
    excl = {}
    for c in corrs:
        _, xc = R._test_cell(core, ds, fds, c, 3, ev, "full")
        sd_co = D._restd_stats(core.raw_acts_from_emb(xc.float(), art))[1][0]
        excl[c] = (sd <= D.SIGMA_LIVE) | (sd_co <= D.SIGMA_LIVE)
    C3 = torch.stack(list(excl.values())).any(0)
    sets = {"F": F, "C3": C3}
    pkgC = {"definition": f"excluded = deployed sigma <= {D.SIGMA_LIVE} or sigma (clean test / cell) <= {D.SIGMA_LIVE}",
            "clean_test": {"n_excluded": int(clean_excl.sum()), "n_live": int((~clean_excl).sum()),
                           "n_excluded_and_F": int((clean_excl & F).sum())},
            "sev3_cells": {c: {"n_excluded": int(e.sum()), "n_live": int((~e).sum()), "n_excluded_and_F": int((e & F).sum()),
                               "n_excluded_not_F": int((e & ~F).sum())} for c, e in excl.items()},
            "sev3_mean_n_live": sum(int((~e).sum()) for e in excl.values()) / len(excl),
            "C3_union": {"n": int(C3.sum()), "n_and_F": int((C3 & F).sum()), "F_subset_of_C3": bool((F & ~C3).sum() == 0)}}
    print(f"[pkgC] clean {pkgC['clean_test']} C3 {pkgC['C3_union']} ({time.time()-t0:.0f}s)", flush=True)

    # --- clean scores -------------------------------------------------------------------------------
    def score_all(dep, rs, y):
        return {sn: {v: D._score_std(a, y, art, core, binary) for v, a in variants(dep, rs, m).items()}
                for sn, m in sets.items()}
    clean = score_all(dep_cl, rs_cl, y_te)

    # --- pass 2: every cell -------------------------------------------------------------------------
    per_cell, gate_act = {}, 0.0
    for c, s, cell, rows, xc in D._cells(core, ds, fds, corrs, SEVS, ev, row_te, dev):
        y = y_te[rows]
        dep, rs = core.std_acts_from_emb(xc, art), R.restandardize(xc, art, core)
        raw = core.raw_acts_from_emb(xc, art)
        mu_b, sd_b = D._restd_stats(raw)
        gate_act = max(gate_act, float(((raw - mu_b) / (sd_b + D.EPS) - rs).abs().max()))
        sh_dep = (dep - dep_cl[rows]).abs().mean(0)
        sh_rs = (rs - rs_cl[rows]).abs().mean(0)
        d = {"scores": score_all(dep, rs, y), "shift": {}}
        for sn, m in {"all": torch.ones(K, dtype=torch.bool), "L": ~F, "F": F, "C3": C3, "not_C3": ~C3}.items():
            d["shift"][sn] = {"deployed": set_mean(sh_dep, m), "restd": set_mean(sh_rs, m), "n_atoms": int(m.sum())}
        if nF:
            d["F_active_frac"] = float((raw[:, F] > 0).float().mean())
        per_cell[cell] = d
        sc = d["scores"]["F"]
        print(f"[{cell}] auc " + " ".join(f"{v}={sc[v]['auc']:.4f}" for v in VARIANTS)
              + f" | shift dep all={d['shift']['all']['deployed']:.3f} L={d['shift']['L']['deployed']:.3f}"
              + f" F={d['shift']['F']['deployed']} ({time.time()-t0:.0f}s)", flush=True)

    # --- severity means -----------------------------------------------------------------------------
    def sev_mean(fn, s):
        vals = [fn(d) for cell, d in per_cell.items() if cell.endswith(f"_s{s}")]
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 6) if vals else None

    per_sev = {}
    for s in SEVS:
        ps = {"scores": {sn: {v: {k: sev_mean(lambda d, sn=sn, v=v, k=k: d["scores"][sn][v][k], s)
                                  for k in ("auc", "bal_acc", "acc")} for v in VARIANTS} for sn in sets},
              "shift": {sn: {k: sev_mean(lambda d, sn=sn, k=k: d["shift"][sn][k], s) for k in ("deployed", "restd")}
                        for sn in ("all", "L", "F", "C3", "not_C3")}}
        if nF:
            ps["F_active_frac"] = sev_mean(lambda d: d["F_active_frac"], s)
        per_sev[f"sev{s}"] = ps
    all50 = {sn: {v: round(sum(d["scores"][sn][v]["auc"] for d in per_cell.values()) / len(per_cell), 6)
                  for v in VARIANTS} for sn in sets}

    # --- gates --------------------------------------------------------------------------------------
    st = json.loads((HERE / "recovery" / ds / "cfm.json").read_text())
    tr = json.loads((HERE / "recovery" / ds / "cfm_translation.json").read_text())
    s3 = per_sev["sev3"]
    cell_dev = {m: max(abs(per_cell[c]["scores"]["F"][v]["auc"] - st["per_cell_auc"][m][c]) for c in st["per_cell_auc"][m])
                for v, m in (("a", "b0"), ("b", "restd"))}
    g_auc = {"b_sev3_auc": [s3["scores"]["F"]["b"]["auc"], st["methods_auc"]["restd"]["sev3"]],
             "a_sev3_auc": [s3["scores"]["F"]["a"]["auc"], st["methods_auc"]["b0"]["sev3"]],
             "b_clean_auc": [clean["F"]["b"]["auc"], st["clean_auc"]["restd"]],
             "a_clean_auc": [clean["F"]["a"]["auc"], st["clean_auc"]["b0"]],
             "max_abs_dev_per_cell_auc_vs_stored(4dp)": {k: round(v, 6) for k, v in cell_dev.items()}}
    pass_auc = all(abs(x - y) <= TOL_AUC for x, y in (g_auc["b_sev3_auc"], g_auc["a_sev3_auc"],
                                                       g_auc["b_clean_auc"], g_auc["a_clean_auc"]))
    t3 = tr["per_severity"]["sev3"]
    g_shift = {"deployed_all": [s3["shift"]["all"]["deployed"], t3["std_shift_deployed"]],
               "restd_all": [s3["shift"]["all"]["restd"], t3["std_shift_own"]]}
    pass_shift = all(abs(x - y) <= 1e-3 * max(1.0, abs(y)) for x, y in g_shift.values())
    gates = {"G_auc (|dev| <= 0.001, sev-3 mean over ten cells and clean, vs recovery/<ds>/cfm.json)": g_auc,
             "G_auc_pass": pass_auc,
             "G_shift (rel dev <= 1e-3 vs recovery/<ds>/cfm_translation.json per_severity.sev3)": g_shift,
             "G_shift_pass": pass_shift, "restd_from_batch_stats_max_abs_act_dev": gate_act}

    # --- reading (rules 1-5 of the spec, F set, severity-3 AUROC) -----------------------------------
    a3 = {v: s3["scores"]["F"][v]["auc"] for v in VARIANTS}
    gain = a3["b"] - a3["a"]
    kc = (a3["c"] - a3["a"]) / gain if gain else None
    kd = (a3["d"] - a3["a"]) / gain if gain else None
    if not (pass_auc and pass_shift):
        rule = "1: gate failed, no reading"
    elif nF == 0:
        rule = "2 (trivially): F is empty, (c) = (b)"
    elif kc is not None and kc >= 0.8:
        rule = "2: (c) keeps >= 0.8 of the gain, not driven by the floored atoms"
    elif kd is not None and kd > 0.5 and kc < 0.5:
        rule = "3: (d) gives most of the gain and (c) < half, driven by the floored atoms"
    else:
        rule = "4: between, report both numbers, no reading"
    reading = {"gain_b_minus_a": round(gain, 6), "share_c": None if kc is None else round(kc, 4),
               "share_d": None if kd is None else round(kd, 4), "rule": rule,
               "rule5_shift_sev3": {k: s3["shift"][k] for k in ("all", "L", "F")}}

    summary = {"dataset": ds, "family": FAM, "K": K, "model_dir": str(model_dir.relative_to(REPO)),
               "git_sha": R._git_sha(),
               "n_test": int(len(y_te)), "severities": list(SEVS), "floored_set": floor_info,
               "F_active_frac_clean_test": F_active_clean, "package_C": pkgC,
               "variants": VDEF, "restd_definition": D.RESTD_DEF,
               "shift_definition": "mean over the atoms of the set of E_images |c~co - c~cl| (paired test images); "
                                   "deployed = core.std_acts_from_emb for both, restd = ReStd of the cell vs ReStd "
                                   "of the clean test set (std_shift_deployed / std_shift_own of Package D)",
               "gates": gates, "reading_F_sev3": reading, "clean": clean, "per_severity": per_sev,
               "mean_50cells_auc": all50, "per_cell": per_cell, "runtime_s": round(time.time() - t0, 1)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    out.with_suffix(".md").write_text(render_md(summary))
    print(f"[done] {out}\n{json.dumps(gates, indent=1)}\n{json.dumps(reading, indent=1)}", flush=True)


def _f(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def render_md(S):
    ds, s3 = S["dataset"], S["per_severity"]["sev3"]
    fi, pc = S["floored_set"], S["package_C"]
    L = [f"# CFM {ds}: floored atoms and ReStd", "",
         f"Model `{S['model_dir']}`, K = {S['K']}, n_test = {S['n_test']}, git {S['git_sha']}.", "",
         f"- F: `{fi['vector']}`, rule {fi['rule']}; |F| = {fi['n_F']}, |L| = {fi['n_L']}, "
         f"min sigma on L = {fi['sigma_min_L']:.3g}.",
         f"- Package C excluded: clean test {pc['clean_test']['n_excluded']} (of which F {pc['clean_test']['n_excluded_and_F']}); "
         f"sev-3 mean n_live {pc['sev3_mean_n_live']:.1f}; C3 union {pc['C3_union']['n']} (of which F {pc['C3_union']['n_and_F']}).",
         f"- Share of F entries > 0: clean test {_f(S['F_active_frac_clean_test'])}, sev-3 cells {_f(s3.get('F_active_frac'))}.", "",
         "## Gates", ""]
    g = S["gates"]
    for k, v in g.items():
        L.append(f"- {k}: {v}")
    for sn in ("F", "C3"):
        L += ["", f"## Variants, set S = {sn}", "",
              "| variant | clean AUROC | sev-1 AUROC | sev-3 AUROC | sev-5 AUROC | sev-3 bal_acc | 50-cell AUROC |",
              "|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            ps = S["per_severity"]
            L.append(f"| ({v}) {S['variants'][v]} | {_f(S['clean'][sn][v]['auc'])} | {_f(ps['sev1']['scores'][sn][v]['auc'])} | "
                     f"{_f(s3['scores'][sn][v]['auc'])} | {_f(ps['sev5']['scores'][sn][v]['auc'])} | "
                     f"{_f(s3['scores'][sn][v]['bal_acc'])} | {_f(S['mean_50cells_auc'][sn][v])} |")
    L += ["", "## Standardized per-image shift (mean over atoms of E|c~co - c~cl|)", "",
          "| atoms | n | sev-1 deployed | sev-1 ReStd | sev-3 deployed | sev-3 ReStd | sev-5 deployed | sev-5 ReStd |",
          "|---|---|---|---|---|---|---|---|"]
    first = next(iter(S["per_cell"].values()))["shift"]
    for sn in ("all", "L", "F", "C3", "not_C3"):
        ps = S["per_severity"]
        L.append(f"| {sn} | {first[sn]['n_atoms']} | " + " | ".join(
            f"{_f(ps[f'sev{s}']['shift'][sn]['deployed'], 3)} | {_f(ps[f'sev{s}']['shift'][sn]['restd'], 3)}" for s in (1, 3, 5)) + " |")
    r = S["reading_F_sev3"]
    L += ["", "## Reading (F, sev-3 AUROC)", "",
          f"gain (b)-(a) = {r['gain_b_minus_a']:.4f}; share kept by (c) = {r['share_c']}; share given by (d) = {r['share_d']}.",
          f"Rule {r['rule']}.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()

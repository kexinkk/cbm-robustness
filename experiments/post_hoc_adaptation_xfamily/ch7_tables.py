"""Ch 7 tables from files on disk (Package E of the recovery study, 2026-11-09).

Reads only json; no jobs. Re-runnable: picks up the Package A-D outputs
(`recovery/<ds>/<fam>_{exploss,restd_mixed,moments,translation}.json`) when they exist.

Definitions (fractions of the task metric; the md shows gains / costs in points = x100):
  metric        top-1 on ImageNet and CUB, AUROC on SkinCon and Derm7pt (balanced accuracy as a second block)
  drop          stock clean - stock corrupted                 (decomp.json `drop`, mean over the cells of the scope)
  T_read        readout term of Ch 4's decomposition           (decomp.json `readout_misalignment`)
  G_m           method corrupted - stock corrupted             (stock corrupted = decomp `D_co`, checked = recovery b0)
  kappa_m       stock clean - method clean                     (recovery `clean` / `clean_auc`)
  S_m           G_m / T_read                                   (50 cells: equals results_registry.readout_closed)
  T_read^m      T_read - G_m - kappa_m                         (residual readout term under method m)
  scope         "sev3" = mean over the ten corruptions at severity 3; "all" = mean over the 50 cells.
Balanced accuracy has no decomposition, so its block carries stock / ReStd scores, G and kappa only.

E1 accuracy table, E2 ranges, E3 CUB class-map table, E4 App G grids (sev 3 next to all sev, no CONDA),
E5 explanation table at severity 3 (+ Package A columns when present).

Usage: .conda/bin/python experiments/post_hoc_adaptation_xfamily/ch7_tables.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from exp_common import results_registry as rr  # noqa: E402

REC = HERE / "recovery"
EXP = REPO / "experiments"
CORRS = rr.CORRS
SEVS = rr.SEVS
CELLS = rr.CELLS
DATASETS = ["imagenet", "cub", "skincon", "derm7pt"]
MODELS = {"imagenet": ["dcbm", "lfcbm", "pcbm", "salfcbm", "cfm"],
          "cub": ["dcbm", "lfcbm", "pcbm", "salfcbm", "slcbm", "cfm"],
          "skincon": ["dcbm", "lfcbm", "pcbm", "salfcbm", "slcbm", "cfm"],
          "derm7pt": ["dcbm", "lfcbm", "pcbm", "salfcbm", "slcbm", "cfm"]}
REFS = ["lp", "zs", "laion_lp", "laion_zs"]
METHODS = ["restd", "cr", "lpr", "cr_lpr"]          # restd_refit excluded (spec §0)
GRID_METHODS = ["b0"] + METHODS
NAME = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "salfcbm": "SALF-CBM", "slcbm": "SL-CBM",
        "cfm": "CFM", "lp": "CLIP LP", "zs": "CLIP ZS", "laion_lp": "LAION LP", "laion_zs": "LAION ZS",
        "b0": "stock", "restd": "ReStd", "cr": "CR", "lpr": "LPR", "cr_lpr": "CR+LPR"}
SKIN = ("skincon", "derm7pt")


def loadj(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None


def scope_cells(scope):
    return CELLS if scope == "all" else [f"{c}_s{scope[3:]}" for c in CORRS]


def r4(x):
    return None if x is None else round(float(x), 4)


def pkeys(metric):
    return ("per_cell", "clean") if metric == "acc" else (f"per_cell_{metric}", f"clean_{metric}")


# ------------------------------------------------------------------------------ E1
def e1_pair(ds, fam):
    r, d = rr.recovery(ds, fam), rr.decomp(ds, fam)
    if r is None:
        return None
    metric = "auc" if ds in SKIN else "acc"
    pc_key, cl_key = pkeys(metric)
    pc, cl = r[pc_key], r[cl_key]
    out = {"metric": metric, "clean_stock": cl["b0"]}
    checks = {}
    for scope in ("sev3", "all"):
        cells = scope_cells(scope)
        row = {}
        stock = mean([pc["b0"][c] for c in cells])
        row["stock_corrupted"] = r4(stock)
        if d is not None:
            dco = mean([d["cells"][c]["D_co"] for c in cells])
            row["drop"] = r4(mean([d["cells"][c]["drop"] for c in cells]))
            row["T_read"] = r4(mean([d["cells"][c]["readout_misalignment"] for c in cells]))
            row["T_enc"] = r4(mean([d["cells"][c]["encoder_loss"] for c in cells]))
            checks[f"max|D_co - b0| {scope}"] = r4(max(abs(d["cells"][c]["D_co"] - pc["b0"][c]) for c in cells))
            ro = mean([d["cells"][c]["readout_misalignment"] for c in cells])
        else:
            dco, ro = None, None
            row["drop"] = r4(cl["b0"] - stock)
        for m in METHODS:
            if m not in pc:
                continue
            mc = mean([pc[m][c] for c in cells])
            base = dco if dco is not None else stock
            G = mc - base
            kap = cl["b0"] - cl[m]
            row[m] = {"corrupted": r4(mc), "clean": cl[m], "G": r4(G), "kappa": r4(kap),
                      "S": r4(G / ro) if ro else None,
                      "T_read_resid": r4(ro - G - kap) if ro is not None else None}
        out[scope] = row
    rc = rr.readout_closed(ds, fam)
    if rc is not None:
        checks["max|S_all - readout_closed|"] = r4(max(abs(out["all"][m]["S"] - rc[m])
                                                      for m in METHODS if m in rc and out["all"].get(m)))
    out["checks"] = checks
    if ds in SKIN:   # balanced accuracy block: stock and ReStd (no decomposition)
        pcb, clb = r["per_cell_bal_acc"], r["clean_bal_acc"]
        b = {}
        for scope in ("sev3", "all"):
            cells = scope_cells(scope)
            st = mean([pcb["b0"][c] for c in cells])
            rs = mean([pcb["restd"][c] for c in cells])
            b[scope] = {"stock": r4(st), "restd": r4(rs), "G": r4(rs - st)}
        b["clean"] = {"stock": clb["b0"], "restd": clb["restd"], "kappa": r4(clb["b0"] - clb["restd"])}
        out["bal_acc"] = b
    return out


# ------------------------------------------------------------------------------ E2
def e2_ranges(e1):
    """min / max over the models named in a Ch 7 sentence, at sev 3 and over the 50 cells."""
    specs = [
        ("ReStd share, ImageNet without CFM", "imagenet", ["dcbm", "lfcbm", "pcbm", "salfcbm"], "restd", "S"),
        ("ReStd share, ImageNet all models", "imagenet", MODELS["imagenet"], "restd", "S"),
        ("ReStd share, CUB without CFM", "cub", ["dcbm", "lfcbm", "pcbm", "salfcbm", "slcbm"], "restd", "S"),
        ("ReStd share, CUB all models", "cub", MODELS["cub"], "restd", "S"),
        ("ReStd clean cost, ImageNet + CUB", ("imagenet", "cub"), None, "restd", "kappa"),
        ("CR share, ImageNet", "imagenet", MODELS["imagenet"], "cr", "S"),
        ("CR share, CUB", "cub", MODELS["cub"], "cr", "S"),
        ("LPR share, ImageNet", "imagenet", MODELS["imagenet"], "lpr", "S"),
        ("LPR share, CUB", "cub", MODELS["cub"], "lpr", "S"),
        ("LPR residual readout term, ImageNet", "imagenet", MODELS["imagenet"], "lpr", "T_read_resid"),
        ("LPR residual readout term, CUB", "cub", MODELS["cub"], "lpr", "T_read_resid"),
        ("ReStd residual readout term, ImageNet", "imagenet", MODELS["imagenet"], "restd", "T_read_resid"),
        ("ReStd residual readout term, CUB", "cub", MODELS["cub"], "restd", "T_read_resid"),
        ("LPR clean cost, ImageNet", "imagenet", MODELS["imagenet"], "lpr", "kappa"),
        ("LPR clean cost, CUB", "cub", MODELS["cub"], "lpr", "kappa"),
        ("ReStd gain (AUROC), SkinCon", "skincon", MODELS["skincon"], "restd", "G"),
        ("ReStd gain (AUROC), Derm7pt", "derm7pt", MODELS["derm7pt"], "restd", "G"),
        ("CR gain (AUROC), SkinCon", "skincon", MODELS["skincon"], "cr", "G"),
        ("CR gain (AUROC), Derm7pt", "derm7pt", MODELS["derm7pt"], "cr", "G"),
        ("LPR gain (AUROC), SkinCon", "skincon", MODELS["skincon"], "lpr", "G"),
        ("LPR gain (AUROC), Derm7pt", "derm7pt", MODELS["derm7pt"], "lpr", "G"),
    ]
    out = []
    for label, dss, fams, m, q in specs:
        pairs = ([(d, f) for d in dss for f in MODELS[d]] if isinstance(dss, tuple) else [(dss, f) for f in fams])
        row = {"quantity": label, "method": m, "field": q, "models": [f"{d}/{f}" for d, f in pairs]}
        for scope in ("sev3", "all"):
            vals = {f"{d}/{f}": e1[d][f][scope][m][q] for d, f in pairs
                    if e1[d].get(f) and e1[d][f][scope].get(m) and e1[d][f][scope][m][q] is not None}
            if vals:
                lo = min(vals, key=vals.get); hi = max(vals, key=vals.get)
                row[scope] = {"min": vals[lo], "argmin": lo, "max": vals[hi], "argmax": hi}
        out.append(row)
    # balanced accuracy ReStd gains on the skin sets
    for ds in SKIN:
        vals = {s: {f: e1[ds][f]["bal_acc"][s]["G"] for f in MODELS[ds] if e1[ds].get(f)} for s in ("sev3", "all")}
        row = {"quantity": f"ReStd gain (balanced accuracy), {ds}", "method": "restd", "field": "G_bal_acc",
               "models": MODELS[ds]}
        for s, v in vals.items():
            lo = min(v, key=v.get); hi = max(v, key=v.get)
            row[s] = {"min": v[lo], "argmin": lo, "max": v[hi], "argmax": hi}
        out.append(row)
    return out


# ------------------------------------------------------------------------------ E3
def e3_classmap():
    out = {}
    for fam in MODELS["cub"]:
        row = {}
        for m, suf in (("b0", ""), ("restd", "_restd"), ("cr", "_cr"), ("lpr", "_lpr")):
            d = loadj(EXP / "concept_localization" / "cub" / f"{fam}{suf}" / "localization.json")
            if d is None:
                continue
            row[m] = {}
            for s in ("3", "5"):
                ps = d["per_severity_mean"].get(s)
                if ps is None:
                    continue
                rho_key = "class_rho_vs_clean" if m == "b0" else "class_rho_vs_ref"
                row[m][f"sev{s}"] = {"sauc_obj_class": r4(ps.get("sauc_obj_class")),
                                     "class_rho": r4(ps.get(rho_key)), "class_rho_field": rho_key,
                                     "acc": r4(ps.get("acc")), "n": ps.get("n")}
        out[fam] = row
    return out


# ------------------------------------------------------------------------------ E4
def e4_grids():
    out = {}
    for ds in DATASETS:
        out[ds] = {}
        metrics = ("auc", "bal_acc") if ds in SKIN else ("acc",)
        for fam in MODELS[ds]:
            r = rr.recovery(ds, fam)
            if r is None:
                continue
            out[ds][fam] = {}
            for metric in metrics:
                pc_key, cl_key = pkeys(metric)
                pc, cl = r[pc_key], r[cl_key]
                out[ds][fam][metric] = {m: {"sev3": r4(mean([pc[m][c] for c in scope_cells("sev3")])),
                                            "all": r4(mean([pc[m][c] for c in CELLS])),
                                            "clean": cl[m], "cost_pp": r4(100 * (cl["b0"] - cl[m]))}
                                        for m in GRID_METHODS}
    return out


# ------------------------------------------------------------------------------ E5
def e5_explain():
    out = {}
    for ds in DATASETS:
        out[ds] = {}
        for fam in MODELS[ds] + REFS:
            ex = rr.recovery_explain(ds, fam)
            if ex is None:
                continue
            row = {"n_pop": ex["n_pop"], "topk": ex.get("topk")}
            for m in GRID_METHODS:
                ps = ex["per_severity"].get(m, {}).get("sev3")
                if ps:
                    row[m] = {"jaccard5_sev3": ps["jaccard5"], "jac_cost_sev3": ps["jac_cost"],
                              "jaccard5_all": ex["methods"][m]["jaccard5"]}
            el = loadj(REC / ds / f"{fam}_exploss.json")
            if el is not None:
                row["exploss_sev3"] = {m: {k: el["per_severity"][m]["sev3"].get(k) for k in ("F", "L_E")}
                                       for m in GRID_METHODS if m in el["per_severity"]}
            out[ds][fam] = row
    return out


# ------------------------------------------------------------------------------ A-D pickup
def packages_ad():
    out = {}
    for suf in ("exploss", "restd_mixed", "moments", "translation"):
        got = {}
        for ds in DATASETS:
            for fam in MODELS[ds]:
                d = loadj(REC / ds / f"{fam}_{suf}.json")
                if d is not None:
                    got[f"{ds}/{fam}"] = d.get("summary_sev3", d.get("methods"))
        out[suf] = {"n_pairs": len(got), "pairs": got}
    return out


# ------------------------------------------------------------------------------ cross-checks (spec §6)
EXPECTED = {
    ("S", "restd", "sev3", "imagenet"): {"dcbm": 0.77, "lfcbm": 0.62, "pcbm": 0.63, "salfcbm": 0.64},
    ("S", "restd", "sev3", "cub"): {"dcbm": 0.76, "lfcbm": 0.69, "pcbm": 0.72, "salfcbm": 0.67, "slcbm": 0.75},
    ("T_read_resid", "lpr", "all", "imagenet"): {"dcbm": -0.012, "lfcbm": -0.017, "pcbm": -0.014,
                                                 "salfcbm": -0.013, "cfm": -0.010},
    ("T_read_resid", "lpr", "all", "cub"): {"dcbm": 0.005},
}
EXPECTED_SAUC = {"b0": 0.670, "restd": 0.677, "cr": 0.680, "lpr": 0.683}   # CUB DCBM sev 3


def cross_checks(e1, e3):
    rows = []
    for (q, m, scope, ds), exp in EXPECTED.items():
        nd = 2 if q == "S" else 3
        for fam, v in exp.items():
            got = e1[ds][fam][scope][m][q]
            rows.append({"check": f"{q} {NAME[m]} {scope} {ds} {NAME[fam]}", "expected": v, "got": got,
                         "match": round(got, nd) == v})
    for m, v in EXPECTED_SAUC.items():
        got = e3["dcbm"][m]["sev3"]["sauc_obj_class"]
        rows.append({"check": f"CUB DCBM sev3 class-map object sAUC {NAME[m]}", "expected": v, "got": got,
                     "match": round(got, 3) == v})
    return rows


# ------------------------------------------------------------------------------ markdown
def f(x, nd=3, pp=False, sign=False):
    if x is None:
        return "--"
    v = 100 * x if pp else x
    nd = 1 if pp else nd
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def md(summary):
    L = ["# Ch 7 tables (generated by ch7_tables.py)", "",
         "Fractions of the task metric unless marked pp (points = x100). Top-1 on ImageNet / CUB, AUROC on "
         "SkinCon / Derm7pt. sev3 = mean over the ten corruptions at severity 3; all = mean over the 50 cells. "
         "G = method - stock on corrupted, kappa = stock clean - method clean, S = G / T_read, "
         "T_read^m = T_read - G - kappa. restd_refit excluded.", ""]
    L += ["## Cross-checks (spec §6)", "", "| check | expected | got | match |", "|---|---|---|---|"]
    for c in summary["cross_checks"]:
        L.append(f"| {c['check']} | {c['expected']} | {c['got']} | {'yes' if c['match'] else 'NO'} |")
    L += ["", "## E1 accuracy table", ""]
    for ds in DATASETS:
        for scope in ("sev3", "all"):
            L += [f"### {ds}, {scope}", "",
                  "| model | drop | T_read | " + " | ".join(f"{NAME[m]} G (pp) | {NAME[m]} kappa (pp) | {NAME[m]} S | "
                                                           f"{NAME[m]} T_read^m" for m in METHODS) + " |",
                  "|---|---|---|" + "---|" * (4 * len(METHODS))]
            for fam in MODELS[ds]:
                e = summary["E1"][ds].get(fam)
                if not e:
                    continue
                row = e[scope]
                cells = [f(row.get("drop")), f(row.get("T_read"))]
                for m in METHODS:
                    x = row.get(m) or {}
                    cells += [f(x.get("G"), pp=True, sign=True), f(x.get("kappa"), pp=True, sign=True),
                              f(x.get("S"), 2), f(x.get("T_read_resid"), 3, sign=True)]
                L.append(f"| {NAME[fam]} | " + " | ".join(cells) + " |")
            L.append("")
        if ds in SKIN:
            L += [f"### {ds}, balanced accuracy (stock / ReStd)", "",
                  "| model | stock sev3 | ReStd sev3 | G sev3 (pp) | stock all | ReStd all | G all (pp) | "
                  "clean stock | clean ReStd | kappa (pp) |", "|---|---|---|---|---|---|---|---|---|---|"]
            for fam in MODELS[ds]:
                b = summary["E1"][ds][fam]["bal_acc"]
                L.append(f"| {NAME[fam]} | {f(b['sev3']['stock'])} | {f(b['sev3']['restd'])} | "
                         f"{f(b['sev3']['G'], pp=True, sign=True)} | {f(b['all']['stock'])} | {f(b['all']['restd'])} | "
                         f"{f(b['all']['G'], pp=True, sign=True)} | {f(b['clean']['stock'])} | "
                         f"{f(b['clean']['restd'])} | {f(b['clean']['kappa'], pp=True, sign=True)} |")
            L.append("")
    L += ["### Checks per pair (D_co vs b0, S vs readout_closed)", "", "| pair | check | value |", "|---|---|---|"]
    for ds in DATASETS:
        for fam in MODELS[ds]:
            for k, v in summary["E1"][ds][fam]["checks"].items():
                L.append(f"| {ds}/{fam} | {k} | {v} |")
    L += ["", "## E2 ranges", "", "| quantity | sev3 min (model) | sev3 max (model) | all min (model) | all max (model) |",
          "|---|---|---|---|---|"]
    for r in summary["E2"]:
        def mm(s, k):
            x = r.get(s)
            return "--" if not x else f"{x[k]:.3f} ({x['arg' + k]})"
        L.append(f"| {r['quantity']} ({r['field']}) | {mm('sev3', 'min')} | {mm('sev3', 'max')} | "
                 f"{mm('all', 'min')} | {mm('all', 'max')} |")
    L += ["", "## E3 CUB class maps (object sAUC of the class map, rho vs reference, top-1, n)", ""]
    for s in ("sev3", "sev5"):
        L += [f"### {s}", "", "| model | " + " | ".join(f"{NAME[m]} sAUC | {NAME[m]} rho | {NAME[m]} acc"
                                                      for m in GRID_METHODS[:4]) + " | n |",
              "|---|" + "---|" * 13]
        for fam, row in summary["E3"].items():
            cells, n = [], None
            for m in GRID_METHODS[:4]:
                x = row.get(m, {}).get(s, {})
                cells += [f(x.get("sauc_obj_class")), f(x.get("class_rho")), f(x.get("acc"))]
                n = n or x.get("n")
            L.append(f"| {NAME[fam]} | " + " | ".join(cells) + f" | {n} |")
        L.append("")
    L += ["stock rho = `class_rho_vs_clean`; method rho = `class_rho_vs_ref`.", "", "## E4 App G grids (no CONDA)", ""]
    for ds in DATASETS:
        for metric, g in [(mt, None) for mt in (("auc", "bal_acc") if ds in SKIN else ("acc",))]:
            L += [f"### {ds}, {metric}", "", "| model | row | " + " | ".join(NAME[m] for m in GRID_METHODS) + " |",
                  "|---|---|" + "---|" * len(GRID_METHODS)]
            for fam in MODELS[ds]:
                x = summary["E4"][ds][fam][metric]
                L.append(f"| {NAME[fam]} | sev 3 | " + " | ".join(f(x[m]["sev3"]) for m in GRID_METHODS) + " |")
                L.append("|  | all sev. | " + " | ".join(f(x[m]["all"]) for m in GRID_METHODS) + " |")
                L.append("|  | clean (cost pp) | " + " | ".join(
                    f"{f(x[m]['clean'])} ({x[m]['cost_pp']:+.1f})" for m in GRID_METHODS) + " |")
            L.append("")
    L += ["## E5 explanation at severity 3 (jaccard5 = shown overlap, jac_cost = clean retention)", ""]
    for ds in DATASETS:
        L += [f"### {ds}", "", "| model | n | " + " | ".join(f"{NAME[m]} J5" for m in GRID_METHODS) + " | " +
              " | ".join(f"{NAME[m]} ret" for m in METHODS) + " | " +
              " | ".join(f"{NAME[m]} F / L_E" for m in GRID_METHODS[:4]) + " |",
              "|---|---|" + "---|" * (len(GRID_METHODS) + len(METHODS) + 4)]
        for fam, row in summary["E5"][ds].items():
            el = row.get("exploss_sev3", {})
            L.append(f"| {NAME[fam]} | {row['n_pop']} | " +
                     " | ".join(f(row.get(m, {}).get("jaccard5_sev3"), 2) for m in GRID_METHODS) + " | " +
                     " | ".join(f(row.get(m, {}).get("jac_cost_sev3"), 2) for m in METHODS) + " | " +
                     " | ".join((f"{f(el[m]['F'])} / {f(el[m]['L_E'])}" if m in el else "--")
                                for m in GRID_METHODS[:4]) + " |")
        L.append("")
    L += ["## Packages A-D on disk", ""]
    for k, v in summary["packages_AD"].items():
        L.append(f"- `{k}`: {v['n_pairs']} / 23 pairs")
    L.append("")
    if summary.get("AD_tables"):
        L += summary["AD_tables"]
    return "\n".join(L) + "\n"


def ad_tables():
    """Short md blocks for Packages B-D (severity 3 means) when the files exist."""
    L = []
    rows = []
    for ds in DATASETS:
        for fam in MODELS[ds]:
            d = loadj(REC / ds / f"{fam}_moments.json")
            if d is None:
                continue
            s = d["per_severity"]["sev3"]
            rows.append(f"| {ds} | {NAME[fam]} | {f(s.get('delta_abs_mean'))} | {f(s.get('logr_abs_mean'))} | "
                        f"{f(d['floor'].get('delta_abs_mean'))} | {f(d['floor'].get('logr_abs_mean'))} | "
                        f"{f(s.get('score_restd'))} | {f(s.get('score_mean_only'))} | {f(s.get('score_scale_only'))} | "
                        f"{f(s.get('score_b0'))} |")
    if rows:
        L += ["## Package C moments (severity 3)", "",
              "| ds | model | mean abs delta | mean abs log r | floor delta | floor log r | ReStd | mean only | "
              "scale only | stock |", "|---|---|---|---|---|---|---|---|---|---|"] + rows + [""]
    rows = []
    for ds in DATASETS:
        for fam in MODELS[ds]:
            d = loadj(REC / ds / f"{fam}_translation.json")
            if d is None:
                continue
            s = d["per_severity"]["sev3"]
            rows.append(f"| {ds} | {NAME[fam]} | {d.get('a_is_c')} | {f(s.get('tau_median'))} | {f(s.get('tau_mean'))} | "
                        f"{f(d.get('spearman_dk_translation'))} | {f(d.get('spearman_dk_spread'))} | "
                        f"{f(s.get('std_shift_deployed'))} | {f(s.get('std_shift_own'))} |")
    if rows:
        L += ["## Package D translation share (severity 3)", "",
              "| ds | model | a_k = c_k | tau median | tau mean | rho(d_k, transl.) | rho(d_k, spread) | "
              "std shift deployed | std shift own |", "|---|---|---|---|---|---|---|---|---|"] + rows + [""]
    rows = []
    for ds in DATASETS:
        for fam in MODELS[ds]:
            d = loadj(REC / ds / f"{fam}_restd_mixed.json")
            if d is None:
                continue
            s = d["per_severity"]["sev3"]
            rows.append(f"| {ds} | {NAME[fam]} | {d['metric']} | {f(s.get('b0'))} | {f(s.get('restd'))} | "
                        f"{f(s.get('restd_mixed_types'))} | {f(s.get('restd_half_clean'))} | "
                        f"{f(s.get('restd_half_clean_on_clean'))} | {f(d.get('clean_b0'))} |")
    if rows:
        L += ["## Package B ReStd on mixed batches (severity 3, primary metric)", "",
              "| ds | model | metric | stock | ReStd per cell | ReStd mixed types | ReStd half clean | "
              "half-clean stats on clean | stock clean |", "|---|---|---|---|---|---|---|---|---|"] + rows + [""]
    return L


def main():
    e1 = {ds: {fam: e1_pair(ds, fam) for fam in MODELS[ds]} for ds in DATASETS}
    e3 = e3_classmap()
    summary = {"generated_by": "experiments/post_hoc_adaptation_xfamily/ch7_tables.py",
               "E1": e1, "E2": e2_ranges(e1), "E3": e3, "E4": e4_grids(), "E5": e5_explain(),
               "packages_AD": packages_ad()}
    summary["cross_checks"] = cross_checks(e1, e3)
    (HERE / "ch7_summary.json").write_text(json.dumps(summary, indent=1))
    summary["AD_tables"] = ad_tables()
    (HERE / "ch7_summary.md").write_text(md(summary))
    for c in summary["cross_checks"]:
        print(f"{'ok ' if c['match'] else 'NO '} {c['check']}: expected {c['expected']} got {c['got']}")
    print(f"[done] {HERE / 'ch7_summary.md'}")


if __name__ == "__main__":
    main()

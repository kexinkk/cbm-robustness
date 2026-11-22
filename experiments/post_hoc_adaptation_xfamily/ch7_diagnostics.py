"""Ch 7 diagnostics, Packages A-D of the recovery study (version 1, 2026-11-09).

Called by run_recovery_xfamily.py (`--mode exploss | restd_mixed | moments | translation`), which builds the
deployed artifacts and the per-method forward spec `method_spec` = {m: (acts_from_z, W, b)}: the identical
objects that produced recovery/<ds>/<fam>.json (stock `b0`, ReStd `restd`, CR `cr`, LPR `lpr`, CR+LPR
`cr_lpr`; `restd_refit` never enters these outputs). Every population is the full test set; a cell (t, s) is
corruption t at severity s; c_k = core.raw_acts_from_emb (the input of the deployed standardization).

  exploss      (A) prediction loss F and explanation loss L_E per method on the stock clean-correct images,
               with Ch 4's definitions (run_explanation_detail.py) and the method's own standardization and
               head; per-cell accuracy (AUROC / balanced accuracy on the skin sets) on the whole cell for
               gate G0; stock F / L_E against `<fam>_explanation_detail.json` for gate G1.
               -> recovery/<ds>/<fam>_exploss.json
  restd_mixed  (B) ReStd with statistics from a mixed batch: the union of the ten cells of a severity
               (mixed types) or the clean test set plus the cell (half clean). -> <fam>_restd_mixed.json
  moments      (C) delta_k = (mu^co - mu)/sigma, r_k = sigma^co/sigma on c_k against the deployed statistics,
               floor on the clean test set, and the two halves of ReStd: mean only (c - mu^co)/sigma and
               scale only (c - mu)/(sigma^co + 1e-6). Per-concept vectors at severity 3 go to
               data/post_hoc_adaptation_xfamily/moments/<ds>/<fam>_sev3.pt. -> <fam>_moments.json
  translation  (D) translation share tau_k = |E Delta_k| / E|Delta_k| of the per-image shift of a_k (the value
               d_k of eq:rq2:dk is computed on: pre-softmax score s_k for DCBM, c_k otherwise), Spearman of
               the severity-pooled d_k with its translation and spread parts, standardized per-image shift
               under the deployed and under each set's own statistics. -> <fam>_translation.json

ReStd here is the runner's `restandardize`: (c - mean_batch) / (std_batch + 1e-6), torch's unbiased std.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score

import run_recovery_xfamily as R
from decomposition.output_metrics import auc as binary_auc
from datasets.paths import DATA_DIR

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EPS = 1e-6                 # restandardize's epsilon
SIGMA_LIVE = 1e-5          # Package C: concepts with deployed sigma or cell sigma below this are excluded
CH = 4096                  # row chunk for the top-k sets

# Package C: which statistics the deployed readout standardizes with, and where the runner reads them.
STD_SOURCE = {
    "dcbm": "sklearn StandardScaler fit on the clean training concept activations (post-softmax); "
            "data/checkpoints/<exp>/scaler.pkl -> dcbm.core.load_artifacts (proj_mean = mean_, proj_std = scale_, "
            "ddof 0); applied in dcbm.core.std_acts_from_emb",
    "lfcbm": "clean-train mean / std of the projection W_c z; <model>/proj_mean.pt, proj_std.pt -> "
             "lfcbm.core.load_artifacts; applied in lfcbm.core.std_acts_from_emb",
    "pcbm": "clean-train mean / std of the projection <z, c_k>/||c_k||^2; <model>/proj_mean.pt, proj_std.pt -> "
            "pcbm.core.load_artifacts; applied in pcbm.core.std_acts_from_emb",
    "salfcbm": "clean-train standardizer of the pooled concept maps salf_c (exported with the GLM-SAGA head); "
               "<model>/proj_mean.pt, proj_std.pt -> salfcbm_fam.core.load_artifacts (lp schema); "
               "applied in lp.core.std_acts_from_emb",
    "cfm": "clean-train standardizer of the dense SAE max activations cfm_max; <model>/proj_mean.pt, proj_std.pt "
           "-> cfm_fam.core.load_artifacts (lp schema); ImageNet: released probe with the scaler folded at export; "
           "applied in lp.core.std_acts_from_emb",
    "slcbm": "SL-CBM's own head has no standardization (Linear on h = LayerNorm(c)); a clean-train standardizer "
             "of h is exported as proj_mean / proj_std and folded into W_g / b_g (clean logits unchanged), so c_k "
             "here is h_k; <model>/proj_mean.pt, proj_std.pt -> slcbm_fam.core.load_artifacts (lp schema); "
             "applied in lp.core.std_acts_from_emb",
}
RESTD_DEF = ("restandardize(z) = (c - c.mean(0)) / (c.std(0) + 1e-6) with c = core.raw_acts_from_emb(z), "
             "the same function for all six models (run_recovery_xfamily.py)")
A_SOURCE = {   # Package D: the value d_k (eq:rq2:dk) is computed on
    "dcbm": ("pre-softmax concept score s_k = z C_k^T / ||C_k||^2 (dcbm.core.presoftmax_acts_from_emb); "
             "c_k is its softmax", "experiments/pruned_concepts_retrain_xfamily/run.py:50-54 (raw_acts: "
             "presoftmax_acts_from_emb for dcbm), used in phase_dk l.80/84"),
    "lfcbm": ("c_k = W_c z (lfcbm.core.raw_acts_from_emb)", "experiments/pruned_concepts_retrain_xfamily/run.py:54"),
    "pcbm": ("c_k = <z, c_k>/||c_k||^2 (pcbm.core.raw_acts_from_emb)", "experiments/pruned_concepts_retrain_xfamily/run.py:54"),
    "salfcbm": ("c_k = salf_c feature (identity concept layer, lp.core.raw_acts_from_emb)",
                "experiments/pruned_concepts_retrain_xfamily/run_feature.py:99 (cz - Xte on the raw features)"),
    "cfm": ("c_k = cfm_max feature (identity concept layer)", "experiments/pruned_concepts_retrain_xfamily/run_feature.py:99"),
    "slcbm": ("c_k = h = LayerNorm(c) feature (identity concept layer)",
              "experiments/pruned_concepts_retrain_xfamily/run_feature.py:99"),
}


# ---------------------------------------------------------------------------------------------- helpers
def _dev():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _topk(cfg, ds, fam):
    return int(cfg["families"][fam][ds].get("topk", 5))


def _eff_W(W):
    """Margin row for 2-row heads (as run_recovery_xfamily.topphi and run_explanation_detail.head_weights)."""
    return torch.stack([W[0] - W[1], W[1] - W[0]]) if W.shape[0] == 2 else W


def topk_set(x, k):
    """Index set of topk_stable(x, k) (ties broken by concept index), returned sorted by index.
    Same set as a stable descending sort, without sorting all K columns."""
    thr = torch.topk(x, k, dim=1).values[:, -1:]
    gt = x > thr
    eq = x == thr
    need = k - gt.sum(1, keepdim=True)
    sel = gt | (eq & (eq.long().cumsum(1) <= need))
    return sel.nonzero()[:, 1].view(-1, k)


def jac(A, B, k):
    inter = (A.unsqueeze(2) == B.unsqueeze(1)).any(2).sum(1).float()
    return inter / (2 * k - inter)


def phi_sets(a, W, cls, k):
    """top-k sets of phi = W[cls] * a, row-chunked."""
    return torch.cat([topk_set(W[cls[r:r + CH]] * a[r:r + CH], k) for r in range(0, len(a), CH)])


def scores(lg, y, binary):
    lg = lg.float()
    pred = lg.argmax(1)
    d = {"acc": float((pred == y).float().mean())}
    if binary:
        lc, yc = lg.cpu(), y.cpu()
        d["auc"] = binary_auc(torch.softmax(lc, 1), yc, lc)
        d["bal_acc"] = float(balanced_accuracy_score(yc.numpy(), pred.cpu().numpy()))
    return d


def _restd_stats(raw):
    return raw.mean(0, keepdim=True), raw.std(0, keepdim=True)


def _mean(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(v) / len(v) if v else None


def _sev_means(per_cell, sevs):
    """per_cell[cell] = {key: value} -> {sev<s>: {key: mean over the ten cells}} and the 50-cell mean."""
    keys = sorted({k for d in per_cell.values() for k, v in d.items() if isinstance(v, (int, float))})
    ps = {f"sev{s}": {k: _r(_mean([d.get(k) for c, d in per_cell.items() if c.endswith(f"_s{s}")])) for k in keys}
          for s in sevs}
    allm = {k: _r(_mean([d.get(k) for d in per_cell.values()])) for k in keys}
    return ps, allm


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _setup(cfg, ds, fds, core, art):
    dev = _dev()
    ev = cfg["eval"]
    sevs = tuple(ev.get("severities", (1, 2, 3, 4, 5)))
    _, X_te, row_te, y_te = R._clean_z(core, fds, cfg["datasets"][ds]["eval_split"])
    binary = art["W_g"].shape[0] == 2
    return dev, ev, sevs, X_te.to(dev), row_te, y_te.to(dev), binary


def _cells(core, ds, fds, corrs, sevs, ev, row_te, dev):
    for c in corrs:
        for s in sevs:
            ids, xc = R._test_cell(core, ds, fds, c, s, ev, "full")
            rows = torch.tensor([row_te[i] for i in ids], device=dev)
            yield c, s, f"{c}_s{s}", rows, xc.float().to(dev)


def _write(ds, fam, suffix, summary, args):
    out = HERE / "recovery" / ds / f"{fam}{args.tag}_{suffix}.json"
    assert not out.exists() or getattr(args, "overwrite_ch7", False) or out.stat().st_size == 0, \
        f"{out} exists (new outputs never overwrite)"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    print(f"[done] {out}", flush=True)


def _stored(ds, fam):
    p = HERE / "recovery" / ds / f"{fam}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _g0(stored, per_cell_scores, clean_scores, binary, methods):
    """max |new - stored| per method over the 50 cells (+ clean), primary metric and balanced accuracy."""
    out = {}
    for metric in (("auc", "bal_acc", "acc") if binary else ("acc",)):
        pk = "per_cell" if metric == "acc" else f"per_cell_{metric}"
        ck = "clean" if metric == "acc" else f"clean_{metric}"
        for m in methods:
            if m not in stored[pk]:
                continue
            devs = [abs(per_cell_scores[m][c][metric] - v) for c, v in stored[pk][m].items()
                    if c in per_cell_scores[m]]
            worst = max(stored[pk][m], key=lambda c: abs(per_cell_scores[m][c][metric] - stored[pk][m][c])
                        if c in per_cell_scores[m] else -1)
            out.setdefault(metric, {})[m] = {"max_abs_dev_cells": _r(max(devs)), "worst_cell": worst,
                                             "n_cells": len(devs),
                                             "clean_abs_dev": _r(abs(clean_scores[m][metric] - stored[ck][m]))}
    return out


# ---------------------------------------------------------------------------------------------- Package A
def run_exploss(*, cfg, ds, fds, fam, bank, K, core, art, corrs, method_spec, args, t0, model_dir, run_config):
    dev, ev, sevs, X_te, row_te, y_te, binary = _setup(cfg, ds, fds, core, art)
    k = _topk(cfg, ds, fam)
    W0 = _eff_W(art["W_g"].float())
    heads = {m: (_eff_W(W.float()) if W is not None else W0) for m, (_, W, _) in method_spec.items()}
    with torch.no_grad():
        a = method_spec["b0"][0](X_te)
        ok = R._logits(a, art, core).argmax(1) == y_te                       # population: stock clean-correct
        pop = ok.nonzero().squeeze(1)
        A_ref = phi_sets(a[pop], W0, y_te[pop], k)                           # E^cl_true of the stock model
        # check the fast top-k against the runner's topk_stable on the first chunk
        x = (W0[y_te[pop[:CH]]] * a[pop[:CH]])
        assert torch.equal(R.topk_stable(x, k)[0].sort(1).values, A_ref[:CH]), "topk_set != topk_stable"
        clean_scores = {}
        for m, (fn, W, b) in method_spec.items():
            clean_scores[m] = scores(R._logits(fn(X_te), art, core, W, b), y_te, binary)
        del a
    per_cell = {m: {} for m in method_spec}
    acc_cells = {m: {} for m in method_spec}
    for c, s, cell, rows, xc in _cells(core, ds, fds, corrs, sevs, ev, row_te, dev):
        y = y_te[rows]
        okc = ok[rows]
        # position of each population image of this cell inside pop / A_ref
        pos = torch.full((len(y_te),), -1, dtype=torch.long, device=dev)
        pos[pop] = torch.arange(len(pop), device=dev)
        sel = okc.nonzero().squeeze(1)
        Ar = A_ref[pos[rows[sel]]]
        with torch.no_grad():
            for m, (fn, W, b) in method_spec.items():
                a_co = fn(xc)                                                # stats over the whole cell
                lg = R._logits(a_co, art, core, W, b)
                acc_cells[m][cell] = scores(lg, y, binary)
                pred = lg.argmax(1)[sel]
                yp, ap = y[sel], a_co[sel]
                E_shown = phi_sets(ap, heads[m], pred, k)
                E_true = phi_sets(ap, heads[m], yp, k)
                J = jac(Ar, E_shown, k)
                Jt = jac(Ar, E_true, k)
                kept = pred == yp
                per_cell[m][cell] = {
                    "F": float((~kept).float().mean()), "L_E": float(1 - J.mean()),
                    "J_kept": float(J[kept].mean()) if kept.any() else None, "n_kept": int(kept.sum()),
                    "J_flipped": float(J[~kept].mean()) if (~kept).any() else None, "n_flipped": int((~kept).sum()),
                    "jaccard5_true": float(Jt.mean()), **acc_cells[m][cell]}
                del a_co, lg
        print(f"[exploss] {cell} " + " ".join(f"{m}:F={per_cell[m][cell]['F']:.3f},LE={per_cell[m][cell]['L_E']:.3f}"
                                             for m in method_spec) + f" ({time.time()-t0:.0f}s)", flush=True)
    # explain-mode file: jac_cost copied through, jaccard5 as a check of the true-class version
    ex_p = HERE / "recovery" / ds / f"{fam}_explain.json"
    ex = json.loads(ex_p.read_text()) if ex_p.exists() else None
    methods, per_sev = {}, {}
    for m in method_spec:
        per_sev[m], methods[m] = _sev_means(per_cell[m], sevs)
        if ex and m in ex["methods"]:
            methods[m]["jac_cost"] = ex["methods"][m]["jac_cost"]
            methods[m]["jaccard5_stored"] = ex["methods"][m]["jaccard5"]
            for s in sevs:
                per_sev[m][f"sev{s}"]["jac_cost"] = ex["per_severity"][m][f"sev{s}"]["jac_cost"]
                per_sev[m][f"sev{s}"]["jaccard5_stored"] = ex["per_severity"][m][f"sev{s}"]["jaccard5"]
    gates = {}
    st = _stored(ds, fam)
    if st is not None:
        gates["G0"] = _g0(st, acc_cells, clean_scores, binary, list(method_spec))
    if ex:
        gates["jaccard5_vs_explain_json"] = {
            m: _r(max(abs(per_cell[m][c]["jaccard5_true"] - v["jaccard5"]) for c, v in ex["per_cell"][m].items()))
            for m in method_spec if m in ex["per_cell"]}
    det_p = REPO / "experiments" / "concept_topk_stability" / ds / f"{fam}_explanation_detail.json"
    if det_p.exists():
        det = json.loads(det_p.read_text())
        dF = [abs(per_cell["b0"][c]["F"] - d["flip_rate"]) for c, d in det["cells"].items()]
        dL = [abs(per_cell["b0"][c]["L_E"] - (1 - d["shown_jaccard"])) for c, d in det["cells"].items()]
        s3 = det["per_severity"]["sev3"]
        gates["G1"] = {"source": str(det_p.relative_to(REPO)), "n_pop_ch4": det["n_pop"], "n_pop": int(len(pop)),
                       "max_abs_dev_F_cells": _r(max(dF)), "max_abs_dev_LE_cells": _r(max(dL)),
                       "sev3_F": [per_sev["b0"]["sev3"]["F"], _r(s3["flip_rate"])],
                       "sev3_LE": [per_sev["b0"]["sev3"]["L_E"], _r(1 - s3["shown_jaccard"])],
                       "pass": max(dF + dL) <= 0.002}
    summary = {"dataset": ds, "family": fam, "bank": bank, "K": K, "topk": k, "n_pop": int(len(pop)),
               "n_test": int(len(y_te)), "severities": list(sevs), "methods_order": list(method_spec),
               "definitions": {
                   "population": "test images the stock model classifies correctly on clean input",
                   "reference": "E^cl_true: top-k of phi = w_y * c~ (stock, clean, margin row for 2-row heads)",
                   "shown": "top-k of phi under method m on the corrupted image, of m's predicted class",
                   "F": "share of the population m gets wrong on the corrupted image",
                   "L_E": "1 - mean J(E^cl_true, E^co,m_shown)",
                   "J_kept / J_flipped": "mean J on the images m keeps correct / gets wrong (counts n_kept / n_flipped)",
                   "jaccard5_true": "mean J(E^cl_true, top-k of m's true-class phi) = explain-mode jaccard5",
                   "acc / auc / bal_acc": "score of m on the whole cell (gate G0)"},
               "run_config": run_config, "gates": gates,
               "clean": {m: clean_scores[m] for m in method_spec},
               "methods": methods, "per_severity": per_sev, "per_cell": per_cell}
    _write(ds, fam, "exploss", summary, args)
    print(json.dumps(gates, indent=1))


# ---------------------------------------------------------------------------------------------- B-D dispatch
def run_nofit(mode, **kw):
    {"restd_mixed": run_restd_mixed, "moments": run_moments, "translation": run_translation}[mode](**kw)


def _score_std(a, y, art, core, binary):
    return scores(R._logits(a, art, core), y, binary)


# ---------------------------------------------------------------------------------------------- Package B
def run_restd_mixed(*, cfg, ds, fds, fam, bank, K, core, art, corrs, method_spec, args, t0, model_dir, run_config):
    dev, ev, sevs, X_te, row_te, y_te, binary = _setup(cfg, ds, fds, core, art)
    std, rs = method_spec["b0"][0], method_spec["restd"][0]
    with torch.no_grad():
        raw_cl = core.raw_acts_from_emb(X_te, art)
        clean = {"b0": _score_std(std(X_te), y_te, art, core, binary),
                 "restd": _score_std(rs(X_te), y_te, art, core, binary)}
    per_cell = {}
    # pass 1: union statistics per severity (float64 streaming sums over the ten cells)
    acc = {s: [0, torch.zeros(K, dtype=torch.float64, device=dev), torch.zeros(K, dtype=torch.float64, device=dev)]
           for s in sevs}
    with torch.no_grad():
        for c, s, cell, rows, xc in _cells(core, ds, fds, corrs, sevs, ev, row_te, dev):
            raw = core.raw_acts_from_emb(xc, art).double()
            acc[s][0] += raw.shape[0]; acc[s][1] += raw.sum(0); acc[s][2] += (raw * raw).sum(0)
        stats = {}
        for s, (n, s1, s2) in acc.items():
            mu = s1 / n
            var = ((s2 - n * mu * mu) / (n - 1)).clamp_min(0)
            stats[s] = (mu.float().unsqueeze(0), var.sqrt().float().unsqueeze(0), n)
        print(f"[restd_mixed] union stats done ({time.time()-t0:.0f}s)", flush=True)
        # pass 2: score
        for c, s, cell, rows, xc in _cells(core, ds, fds, corrs, sevs, ev, row_te, dev):
            y = y_te[rows]
            raw = core.raw_acts_from_emb(xc, art)
            mu_u, sd_u, _ = stats[s]
            both = torch.cat([raw_cl, raw])                                   # equal counts: full test + full cell
            mu_h, sd_h = _restd_stats(both)
            del both
            d = {"b0": _score_std(std(xc), y, art, core, binary),
                 "restd": _score_std(rs(xc), y, art, core, binary),
                 "restd_mixed_types": _score_std((raw - mu_u) / (sd_u + EPS), y, art, core, binary),
                 "restd_half_clean": _score_std((raw - mu_h) / (sd_h + EPS), y, art, core, binary),
                 "restd_half_clean_on_clean": _score_std((raw_cl - mu_h) / (sd_h + EPS), y_te, art, core, binary)}
            per_cell[cell] = d
            print(f"[restd_mixed] {cell} " + " ".join(f"{m}={v['acc']:.4f}" for m, v in d.items())
                  + f" ({time.time()-t0:.0f}s)", flush=True)
    metrics = ("auc", "bal_acc", "acc") if binary else ("acc",)
    out_cells, per_sev, means = {}, {}, {}
    for metric in metrics:
        flat = {cell: {m: v[metric] for m, v in d.items()} for cell, d in per_cell.items()}
        out_cells[metric] = flat
        per_sev[metric], means[metric] = _sev_means(flat, sevs)
    primary = "auc" if binary else "acc"
    st = _stored(ds, fam)
    gates = {}
    if st is not None:
        g2 = {}
        for metric in metrics:
            pk = "per_cell" if metric == "acc" else f"per_cell_{metric}"
            g2[metric] = {m: _r(max(abs(out_cells[metric][c][m] - v) for c, v in st[pk][m].items()))
                          for m in ("b0", "restd")}
        gates["G2_per_cell_restd_vs_stored"] = g2
    summary = {"dataset": ds, "family": fam, "bank": bank, "K": K, "metric": primary,
               "metrics": list(metrics), "severities": list(sevs), "n_test": int(len(y_te)),
               "definitions": {
                   "restd": "per-cell ReStd (statistics of the cell itself)",
                   "restd_mixed_types": "statistics of the union of the ten test cells at the cell's severity "
                                        "(float64 streaming mean / unbiased std), applied to every cell",
                   "restd_half_clean": "statistics of the clean test set plus the corrupted cell (equal counts), "
                                       "scored on the corrupted cell",
                   "restd_half_clean_on_clean": "the same statistics, scored on the clean test set"},
               "restd_definition": RESTD_DEF, "run_config": run_config, "gates": gates,
               "clean_b0": clean["b0"][primary], "clean_restd": clean["restd"][primary], "clean": clean,
               "per_severity": per_sev[primary], "methods": means[primary],
               "per_severity_by_metric": per_sev, "methods_by_metric": means, "per_cell": out_cells}
    _write(ds, fam, "restd_mixed", summary, args)
    print(json.dumps(gates, indent=1))


# ---------------------------------------------------------------------------------------------- Package C
def _moment_summary(mu_co, sd_co, mu, sd):
    delta = (mu_co - mu) / sd
    r = sd_co / sd
    live = (sd > SIGMA_LIVE) & (sd_co > SIGMA_LIVE)
    ad, lr = delta[live].abs(), r[live].log().abs()
    return delta, r, live, {"delta_abs_mean": float(ad.mean()), "delta_abs_median": float(ad.median()),
                            "logr_abs_mean": float(lr.mean()), "logr_abs_median": float(lr.median()),
                            "n_live": int(live.sum())}


def run_moments(*, cfg, ds, fds, fam, bank, K, core, art, corrs, method_spec, args, t0, model_dir, run_config):
    dev, ev, sevs, X_te, row_te, y_te, binary = _setup(cfg, ds, fds, core, art)
    std, rs = method_spec["b0"][0], method_spec["restd"][0]
    mu, sd = art["proj_mean"].float().reshape(-1).to(dev), art["proj_std"].float().reshape(-1).to(dev)
    primary = "auc" if binary else "acc"
    metrics = ("auc", "bal_acc", "acc") if binary else ("acc",)
    with torch.no_grad():
        # deployed standardization reproduced from (mu, sd): sanity check against core.std_acts_from_emb
        raw_cl = core.raw_acts_from_emb(X_te, art)
        std_dev = float(((raw_cl - mu) / sd - std(X_te)).abs().max())
        mu_c, sd_c = _restd_stats(raw_cl)
        _, _, _, floor = _moment_summary(mu_c[0], sd_c[0], mu, sd)
        clean = {"b0": _score_std(std(X_te), y_te, art, core, binary),
                 "restd": _score_std(rs(X_te), y_te, art, core, binary),
                 "mean_only": _score_std((raw_cl - mu_c) / sd, y_te, art, core, binary),
                 "scale_only": _score_std((raw_cl - mu) / (sd_c + EPS), y_te, art, core, binary)}
    vec = {"floor": {"delta": ((mu_c[0] - mu) / sd).cpu(), "r": (sd_c[0] / sd).cpu()}, "mu": mu.cpu(), "sigma": sd.cpu()}
    per_cell, g2 = {}, 0.0
    with torch.no_grad():
        for c, s, cell, rows, xc in _cells(core, ds, fds, corrs, sevs, ev, row_te, dev):
            y = y_te[rows]
            raw = core.raw_acts_from_emb(xc, art)
            mu_co, sd_co = _restd_stats(raw)
            delta, r, live, summ = _moment_summary(mu_co[0], sd_co[0], mu, sd)
            a_rs = (raw - mu_co) / (sd_co + EPS)
            g2 = max(g2, float((a_rs - rs(xc)).abs().max()))
            sc = {"b0": _score_std(std(xc), y, art, core, binary),
                  "restd": _score_std(a_rs, y, art, core, binary),
                  "mean_only": _score_std((raw - mu_co) / sd, y, art, core, binary),
                  "scale_only": _score_std((raw - mu) / (sd_co + EPS), y, art, core, binary)}
            per_cell[cell] = {**summ, **{f"score_{m}": v[primary] for m, v in sc.items()},
                              **({f"bal_acc_{m}": v["bal_acc"] for m, v in sc.items()} if binary else {})}
            if s == 3:
                vec[c] = {"delta": delta.cpu(), "r": r.cpu()}
            print(f"[moments] {cell} |d|={summ['delta_abs_mean']:.3f} |logr|={summ['logr_abs_mean']:.3f} "
                  + " ".join(f"{m}={v[primary]:.4f}" for m, v in sc.items()) + f" ({time.time()-t0:.0f}s)", flush=True)
    per_sev, means = _sev_means(per_cell, sevs)
    vdir = DATA_DIR / "post_hoc_adaptation_xfamily" / "moments" / ds
    vdir.mkdir(parents=True, exist_ok=True)
    vpath = vdir / f"{fam}{args.tag}_sev3.pt"
    torch.save({**vec, "definition": "delta = (mu_co - mu)/sigma, r = sigma_co/sigma per concept; severity 3; "
                                     "floor = clean test vs deployed", "dataset": ds, "family": fam}, vpath)
    gates = {"G2_restd_from_moments_max_abs_act_dev": _r(g2, 8),
             "deployed_std_reproduced_max_abs_dev": _r(std_dev, 8)}
    st = _stored(ds, fam)
    if st is not None:
        pk = "per_cell" if primary == "acc" else f"per_cell_{primary}"
        gates["G2_restd_score_vs_stored"] = _r(max(abs(per_cell[c]["score_restd"] - v) for c, v in st[pk]["restd"].items()))
        gates["b0_score_vs_stored"] = _r(max(abs(per_cell[c]["score_b0"] - v) for c, v in st[pk]["b0"].items()))
    summary = {"dataset": ds, "family": fam, "bank": bank, "K": K, "metric": primary, "severities": list(sevs),
               "standardization": STD_SOURCE[fam], "restd_definition": RESTD_DEF,
               "c_k": "core.raw_acts_from_emb (input of the deployed standardization)",
               "definitions": {
                   "delta_k": "(mu^co_k - mu_k) / sigma_k, mu, sigma = deployed clean-train statistics",
                   "r_k": "sigma^co_k / sigma_k (torch unbiased std of the cell)",
                   "live": f"concepts with sigma_k > {SIGMA_LIVE} and sigma^co_k > {SIGMA_LIVE}; summaries over live",
                   "mean_only": "(c - mu^co) / sigma", "scale_only": "(c - mu) / (sigma^co + 1e-6)",
                   "clean cost": "clean[b0] - clean[method], each ablation with the clean test set's own statistics"},
               "floor": floor, "clean": clean,
               "clean_cost": {m: _r(clean["b0"][primary] - v[primary]) for m, v in clean.items()},
               "vectors_sev3": str(vpath), "run_config": run_config, "gates": gates,
               "per_severity": per_sev, "methods": means, "per_cell": per_cell}
    _write(ds, fam, "moments", summary, args)
    print(json.dumps(gates, indent=1))


# ---------------------------------------------------------------------------------------------- Package D
def run_translation(*, cfg, ds, fds, fam, bank, K, core, art, corrs, method_spec, args, t0, model_dir, run_config):
    dev, ev, sevs, X_te, row_te, y_te, binary = _setup(cfg, ds, fds, core, art)
    std, rs = method_spec["b0"][0], method_spec["restd"][0]
    a_fn = (core.presoftmax_acts_from_emb if fam == "dcbm" else core.raw_acts_from_emb)
    with torch.no_grad():
        a_cl = a_fn(X_te, art)
        c_cl_std = std(X_te)
        c_cl_own = rs(X_te)
        a_is_c = bool(torch.equal(a_cl, core.raw_acts_from_emb(X_te, art)))
    pooled = {"dk": torch.zeros(K, dtype=torch.float64), "transl": torch.zeros(K, dtype=torch.float64),
              "spread": torch.zeros(K, dtype=torch.float64)}
    per_cell, n = {}, 0
    with torch.no_grad():
        for c, s, cell, rows, xc in _cells(core, ds, fds, corrs, sevs, ev, row_te, dev):
            D = a_fn(xc, art) - a_cl[rows]
            Eabs = D.abs().mean(0)
            mD = D.mean(0)
            absE = mD.abs()
            spread = (D - mD).abs().mean(0)
            nz = Eabs > 0
            tau = absE[nz] / Eabs[nz]
            sd_dep = float((std(xc) - c_cl_std[rows]).abs().mean())
            sd_own = float((rs(xc) - c_cl_own[rows]).abs().mean())
            per_cell[cell] = {"tau_median": float(tau.median()), "tau_mean": float(tau.mean()),
                              "Eabs_mean": float(Eabs.mean()), "absE_mean": float(absE.mean()),
                              "spread_mean": float(spread.mean()), "n_concepts_nonzero": int(nz.sum()),
                              "std_shift_deployed": sd_dep, "std_shift_own": sd_own}
            pooled["dk"] += Eabs.double().cpu(); pooled["transl"] += absE.double().cpu()
            pooled["spread"] += spread.double().cpu(); n += 1
            print(f"[translation] {cell} tau_med={per_cell[cell]['tau_median']:.3f} "
                  f"std_dep={sd_dep:.3f} std_own={sd_own:.3f} ({time.time()-t0:.0f}s)", flush=True)
    dk, tr, sp = (pooled[k] / n for k in ("dk", "transl", "spread"))
    rho_t = float(spearmanr(dk.numpy(), tr.numpy())[0])
    rho_s = float(spearmanr(dk.numpy(), sp.numpy())[0])
    pooled_tau = (tr / dk.clamp_min(1e-30))[dk > 0]
    checks = {}
    g = REPO / "experiments" / "pruned_concepts_retrain_xfamily" / "results" / ds / fam / "dk_grids.npz"
    if g.exists():
        z = np.load(g)
        ref = z["dk_test"].mean(axis=(1, 2))
        checks["dk_vs_pruned_concepts_retrain_xfamily"] = {
            "source": str(g.relative_to(REPO)), "spearman": float(spearmanr(ref, dk.numpy())[0]),
            "max_abs_dev": float(np.abs(ref - dk.numpy()).max())}
    per_sev, means = _sev_means(per_cell, sevs)
    summary = {"dataset": ds, "family": fam, "bank": bank, "K": K, "severities": list(sevs),
               "a_k": A_SOURCE[fam][0], "a_k_code": A_SOURCE[fam][1], "a_is_c": a_is_c,
               "definitions": {
                   "Delta_k": "a^co_k - a^cl_k over the paired test images of the cell",
                   "tau_k": "|E Delta_k| / E|Delta_k| (concepts with E|Delta_k| > 0); tau_median / tau_mean over concepts",
                   "d_k": "mean over the 50 cells of E|Delta_k| (eq:rq2:dk)",
                   "translation / spread": "mean over the 50 cells of |E Delta_k| / of E|Delta_k - E Delta_k|",
                   "std_shift_deployed": "mean over concepts and images of |c~^co - c~^cl|, both with the deployed statistics",
                   "std_shift_own": "the same with each set standardized by its own statistics (ReStd on the cell, "
                                    "ReStd on the clean test set)"},
               "spearman_dk_translation": rho_t, "spearman_dk_spread": rho_s,
               "pooled_tau_median": float(pooled_tau.median()), "pooled_tau_mean": float(pooled_tau.mean()),
               "checks": checks, "run_config": run_config,
               "per_severity": per_sev, "methods": means, "per_cell": per_cell}
    _write(ds, fam, "translation", summary, args)
    print(json.dumps({"a_is_c": a_is_c, "rho_t": rho_t, "rho_s": rho_s, **checks}, indent=1))

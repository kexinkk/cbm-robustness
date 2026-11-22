#!/usr/bin/env python
"""Concept loss L_C on the clean-correct images (Ch 4 concept-loss plane; added 2026-11-11).

Definitions in config.yaml.

Per (dataset, model), population = test images the deployed model classifies correctly on clean input
(argmax of Family.logits, as run_explanation_detail.py). Macro concept AUROC (run_concept_auc.macro_auc,
concepts with a single label value in the population are NaN -> dropped, counted) on that population and on
the full test split, clean and per corrupted cell:
    exact     PCBM, SL-CBM: activation k = labelled concept k (Scorer of run_concept_auc / _skin, unchanged)
    matched   all six models: concept matched per attribute on the clean training split, frozen
              (matched_concept of <ds>_failure_analysis/<fam>/concept_auc_matched.json, scores = Family.concepts)
    z_probe   concept probe on the CLIP embedding (Scorer z_probe, refit as in the original runner) on the full
              test split and on the clean-correct images of PCBM and of SL-CBM
L_C = 1 - (AUC_co - 0.5) / (AUC_cl - 0.5) per cell; F = flip rate on the population (corrupted argmax != y).

    python run_concept_loss.py --dataset cub --model pcbm
    python run_concept_loss.py --dataset cub --model z_probe

Output: <dataset>/<model>.json. Restartable (skip unless --force). CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "cub_failure_analysis"),
                str(REPO / "experiments" / "concept_topk_stability")]

from cbm.families import Family  # noqa: E402
from run import git_sha  # noqa: E402  (concept_topk_stability/run.py)
from run_concept_auc import CORRS, SEVS, macro_auc  # noqa: E402
from run_concept_auc_matched import labels_for  # noqa: E402

EXACT = ("pcbm", "slcbm")
FA = REPO / "experiments"


def exact_setup(ds: str, fam: str):
    """(Scorer, labels(ids) -> y primary [N, J], probe info or None)."""
    if ds == "cub":
        import run_concept_auc as m
        _, names, lab = m.label_tables()
        sc = m.Scorer(fam, names, "cpu")
    else:
        import run_concept_auc_skin as m
        names, lab = m.label_fn(ds)
        sc = m.Scorer(ds, fam, names, "cpu")
    probe = sc.fit_probe(lab) if fam == "z_probe" else None
    return sc, (lambda ids: lab(ids)[0]), probe


def clean_correct(ds: str, fam: str):
    """(Family, ids, y, clean-correct bool mask) on the clean test split."""
    F = Family(ds, fam, device="cpu")
    ids, x, y = F.clean("test")
    with torch.no_grad():
        pred = torch.cat([F.logits(x[s:s + 4096]).argmax(1).cpu() for s in range(0, len(x), 4096)])
    return F, list(ids), y, (pred == y)


def predict(F: Family, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([F.logits(x[s:s + 4096]).argmax(1).cpu() for s in range(0, len(x), 4096)])


def auc_rec(s: np.ndarray, y: np.ndarray, rows: np.ndarray | None) -> dict:
    """Macro AUROC on the rows (None = all), with the number of scored concepts."""
    if rows is not None:
        s, y = s[rows], y[rows]
    a, per = macro_auc(s, y)
    return {"auc": a, "n": int(len(y)), "n_scored": int(np.sum(~np.isnan(per)))}


def rows_of(cids: list[str], pop_ids: list[str]) -> np.ndarray:
    pos = {i: n for n, i in enumerate(cids)}
    missing = [i for i in pop_ids if i not in pos]
    assert not missing, f"{len(missing)} population ids missing from the cell"
    return np.array([pos[i] for i in pop_ids])


def lc(a_cl: float, a_co: float) -> float:
    return 1.0 - (a_co - 0.5) / (a_cl - 0.5)


def severity_means(cells: dict, variants: list[str]) -> dict:
    """Per severity: mean over the ten corruptions of AUC_co, L_C (per cell), F; AUC_cl repeated."""
    out = {}
    for s in SEVS:
        names = [f"{c}_s{s}" for c in CORRS]
        r = {}
        if "F" in cells[names[0]]:
            r["F"] = float(np.mean([cells[c]["F"] for c in names]))
        for v in variants:
            r[v] = {"auc_clean": cells["clean"][v]["auc"],
                    "auc_corr": float(np.mean([cells[c][v]["auc"] for c in names])),
                    "L_C": float(np.mean([cells[c][v]["L_C"] for c in names]))}
        out[f"sev{s}"] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("cub", "skincon", "derm7pt"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ds, fam = args.dataset, args.model
    out = HERE / ds / f"{fam}.json"
    if out.exists() and not args.force:
        print(f"[skip] {out} exists"); return
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(0); np.random.seed(0)    # nothing stochastic below; explicit per the repo rule
    grid = ["clean"] + [f"{c}_s{s}" for c in CORRS for s in SEVS]
    res = {"dataset": ds, "model": fam, "git_sha": git_sha(), "corruptions": CORRS, "severities": SEVS}
    cells = {g: {} for g in grid}

    if fam == "z_probe":
        sc, lab, probe = exact_setup(ds, fam)
        res["probe"] = probe
        pops = {}
        for m in EXACT:
            _, ids_m, _, ok_m = clean_correct(ds, m)
            pops[f"{m}_clean_correct"] = [i for i, o in zip(ids_m, ok_m.tolist()) if o]
        res["populations"] = {"full": "full test split"} | {k: len(v) for k, v in pops.items()}
        for g in grid:
            cids, s = sc.scores(g)
            y = lab(cids)
            rec = {"full": auc_rec(s, y, None)}
            for k, p in pops.items():
                rec[k] = auc_rec(s, y, rows_of(cids, p))
            cells[g] = rec
        variants = ["full"] + list(pops)
    else:
        F, ids, y_all, ok = clean_correct(ds, fam)
        pop_ids = [i for i, o in zip(ids, ok.tolist()) if o]
        idpos = {i: n for n, i in enumerate(ids)}
        res.update({"model_dir": str(F.model_dir), "n_test": len(ids), "n_clean_correct": len(pop_ids),
                    "clean_top1": float(ok.float().mean())})
        names, labels_m, primary = labels_for(ds)
        mj = json.loads((FA / f"{ds}_failure_analysis" / fam / "concept_auc_matched.json").read_text())
        midx = np.array(mj["matched_concept"])
        mok = midx >= 0
        res["matched"] = {"source": f"experiments/{ds}_failure_analysis/{fam}/concept_auc_matched.json",
                          "n_matched": int(mok.sum()), "K": mj["K"]}
        sc_ex = lab_ex = None
        if fam in EXACT:
            sc_ex, lab_ex, _ = exact_setup(ds, fam)
        for g in grid:
            if g == "clean":
                cids, z, _ = F.clean("test")
            else:
                corr, sev = g.rsplit("_s", 1)
                cids, z = F.test_cell(corr, int(sev))
            cids = list(cids)
            rows = rows_of(cids, pop_ids)
            rec = {}
            if g != "clean":
                yy = y_all[[idpos[i] for i in pop_ids]]
                rec["F"] = float((predict(F, z[rows]) != yy).float().mean())
            # matched
            with torch.no_grad():
                sm = torch.cat([F.concepts(z[b:b + 4096]).float().cpu() for b in range(0, len(z), 4096)]).numpy()
            m = sm[:, np.where(mok, midx, 0)]
            m[:, ~mok] = 0.0
            ym = labels_m(cids)[primary][0].copy()
            ym[:, ~mok] = 0
            rec["matched_full"] = auc_rec(m, ym, None)
            rec["matched_pop"] = auc_rec(m, ym, rows)
            # exact
            if sc_ex is not None:
                eids, se = sc_ex.scores(g)
                ye = lab_ex(eids)
                rec["exact_full"] = auc_rec(se, ye, None)
                rec["exact_pop"] = auc_rec(se, ye, rows_of(list(eids), pop_ids))
            cells[g] = rec
            print(f"[{ds}/{fam}] {g:32s} " + " ".join(f"{k}={v['auc']:.4f}" for k, v in rec.items() if k != "F")
                  + (f" F={rec['F']:.3f}" if "F" in rec else "") + f" ({time.time()-t0:.0f}s)", flush=True)
        variants = ["matched_full", "matched_pop"] + (["exact_full", "exact_pop"] if sc_ex is not None else [])
    for g in grid[1:]:
        for v in variants:
            cells[g][v]["L_C"] = lc(cells["clean"][v]["auc"], cells[g][v]["auc"])
    res["variants"] = variants
    res["n_dropped_concepts"] = {v: cells["clean"][v.replace("_pop", "_full")]["n_scored"] - cells["clean"][v]["n_scored"]
                                 if v.endswith("_pop") else 0 for v in variants} if fam != "z_probe" else \
        {v: cells["clean"]["full"]["n_scored"] - cells["clean"][v]["n_scored"] for v in variants}
    res["per_severity"] = severity_means(cells, variants)
    res["cells"] = cells
    out.write_text(json.dumps(res, indent=1))
    print(f"[done] {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

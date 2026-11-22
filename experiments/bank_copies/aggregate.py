"""J4 — aggregate CAB grids into a tidy summary.json (notebook does figures).

Per condition: mean±std over seeds of clean_acc + mean_corr, per-severity
mean_corr, per-family mean_corr. Pulls cached reference rows (b0, s3_v1) from
the phase-5 eval dir. Aggregates CAB-Select routing into a confusion matrix.

Missing grids are skipped (partial runs are fine).

Usage:  python aggregate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import exp_common as C  # noqa: E402

CONDITIONS = ("b0", "cab_max", "cab_select", "cab_oracle", "cab_max_refit", "b0_refit")


def _grid_scalars(df: pd.DataFrame) -> dict:
    clean = df[df["corruption"] == "clean"]
    corr = df[df["corruption"] != "clean"]
    return {
        "clean_acc": float(clean["accuracy"].iloc[0]) if not clean.empty else None,
        "mean_corr": float(corr["accuracy"].mean()) if not corr.empty else None,
        "per_severity": {int(s): float(g["accuracy"].mean())
                         for s, g in corr.groupby("severity")},
        "per_family": {str(f): float(g["accuracy"].mean())
                       for f, g in corr.groupby("corruption")},
    }


def _agg_condition(cfg: dict, condition: str) -> dict | None:
    per_seed = []
    for seed in cfg["seeds"]:
        p = C.eval_dir(condition, seed) / "grid.parquet"
        if p.exists():
            per_seed.append(_grid_scalars(pd.read_parquet(p)))
    if not per_seed:
        return None

    def ms(key):
        vals = [r[key] for r in per_seed if r[key] is not None]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n_seeds": len(vals)}

    fams = list(cfg["families"])
    sevs = [int(s) for s in cfg["severities"]]
    return {
        "clean_acc": ms("clean_acc"),
        "mean_corr": ms("mean_corr"),
        "per_severity": {s: float(np.mean([r["per_severity"].get(s, np.nan) for r in per_seed]))
                         for s in sevs},
        "per_family": {f: float(np.mean([r["per_family"].get(f, np.nan) for r in per_seed]))
                       for f in fams},
        "n_seeds": len(per_seed),
    }


def _reference(dataset: str, condition: str) -> dict | None:
    p = REPO_ROOT / "experiments" / "post_hoc_adaptation" / "eval" / dataset / condition / "grid.parquet"
    if not p.exists():
        return None
    return _grid_scalars(pd.read_parquet(p))


def _routing_confusion(cfg: dict) -> dict | None:
    fams = list(cfg["families"])
    bank_order = ["clean"] + fams
    # true corruption (rows: clean + fams) × selected bank (cols: bank_order)
    mat: dict[str, np.ndarray] = {}
    seen = False
    for seed in cfg["seeds"]:
        p = C.eval_dir("cab_select", seed) / "routing.json"
        if not p.exists():
            continue
        seen = True
        for rec in json.load(open(p)):
            true = rec["corruption"]  # "clean" or a family
            row = mat.setdefault(true, np.zeros(len(bank_order)))
            row += np.array(rec["counts"], dtype=float)
    if not seen:
        return None
    # routing accuracy: clean→clean, family→its own bank
    correct = total = 0.0
    for true, row in mat.items():
        total += row.sum()
        tgt = bank_order.index(true) if true in bank_order else None
        if tgt is not None:
            correct += row[tgt]
    return {
        "bank_order": bank_order,
        "confusion": {t: row.tolist() for t, row in mat.items()},
        "routing_accuracy": float(correct / total) if total else None,
    }


def main() -> int:
    cfg = C.load_cfg()
    dataset = cfg["dataset"]
    out = {"dataset": dataset, "model": cfg["model"], "seeds": cfg["seeds"],
           "severity_copies": cfg["severity"], "conditions": {}, "references": {}}

    # fixed conditions + any cab_gate_<mode>_b<beta> sweep dirs discovered on disk
    gate_conds = sorted({p.parent.parent.name
                         for pat in ("cab_gate_*", "cab_rank_*", "cab_pool_*", "*_sev15")
                         for p in (HERE / "eval").glob(f"{pat}/seed*/grid.parquet")})
    for cond in list(CONDITIONS) + gate_conds:
        agg = _agg_condition(cfg, cond)
        if agg:
            out["conditions"][cond] = agg
            print(f"[agg] {cond:22s} clean={agg['clean_acc']['mean']:.4f}±{agg['clean_acc']['std']:.4f} "
                  f"mean_corr={agg['mean_corr']['mean']:.4f}±{agg['mean_corr']['std']:.4f} "
                  f"({agg['n_seeds']} seeds)")

    for ref in ("b0", "s3_v1"):
        r = _reference(dataset, ref)
        if r:
            out["references"][ref] = {"clean_acc": r["clean_acc"], "mean_corr": r["mean_corr"],
                                      "per_severity": r["per_severity"], "per_family": r["per_family"]}
            print(f"[ref] {ref:14s} clean={r['clean_acc']:.4f} mean_corr={r['mean_corr']:.4f}")

    routing = _routing_confusion(cfg)
    if routing:
        out["routing"] = routing
        print(f"[agg] cab_select routing_accuracy={routing['routing_accuracy']:.4f}")

    json.dump(out, open(HERE / "summary.json", "w"), indent=2)
    print(f"[agg] wrote {HERE/'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

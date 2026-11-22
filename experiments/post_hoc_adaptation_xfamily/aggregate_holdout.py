#!/usr/bin/env python
"""Aggregate corruption hold-out runs (added 2026-10-03, RQ4). CPU, seconds.

Paired comparison per corruption c (mean over severities 1-5):
  seen    = recovery fitted on all 10 corruptions, scored on c   (holdout/seen)
  unseen  = recovery fitted without c, scored on c                (holdout/loo)
  retained gain = (unseen - b0) / (seen - b0)   (b0 = frozen deployed head; identical in both)
Cross-category: fit natural -> eval sensor and fit sensor -> eval natural, against
the seen scores on the same eval corruptions.
Writes recovery/<ds>/holdout/summary_<family>.json and prints a table.

    python aggregate_holdout.py --dataset cub --family dcbm
    python aggregate_holdout.py --dataset skincon --family dcbm --metric auc   (2026-10-24: skin sets)

--metric acc (default) reads `per_cell` and writes summary_<family>.json; auc / bal_acc read
`per_cell_<metric>` (binary tasks) and write summary_<family>_<metric>.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIT_METHODS = ("lpr", "cr", "cr_lpr", "restd_refit")


def _corr_mean(per_cell: dict, method: str, corrs) -> float:
    return float(np.mean([v for k, v in per_cell[method].items() if k.rsplit("_s", 1)[0] in corrs]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cub")
    ap.add_argument("--family", required=True)
    ap.add_argument("--metric", default="acc", choices=("acc", "auc", "bal_acc"))
    args = ap.parse_args()
    root = HERE / "recovery" / args.dataset / "holdout"
    seen = json.loads((root / "seen" / f"{args.family}.json").read_text())
    pkey = "per_cell" if args.metric == "acc" else f"per_cell_{args.metric}"
    pc_seen = seen[pkey]
    loo = {}
    for p in sorted((root / "loo").glob(f"{args.family}__*.json")):
        d = json.loads(p.read_text())
        (c,) = d["eval_corruptions"]
        row = {"b0": _corr_mean(pc_seen, "b0", [c]), "restd": _corr_mean(pc_seen, "restd", [c])}
        for m in FIT_METHODS:
            s_, u_ = _corr_mean(pc_seen, m, [c]), _corr_mean(d[pkey], m, [c])
            gain = s_ - row["b0"]
            row[m] = {"seen": s_, "unseen": u_, "drop": s_ - u_,
                      "retained_gain": (u_ - row["b0"]) / gain if abs(gain) > 1e-6 else None}
        loo[c] = row
    cross = {}
    for p in sorted((root / "cross").glob(f"{args.family}__fit-*.json")):
        d = json.loads(p.read_text())
        ev = d["eval_corruptions"]
        b0 = _corr_mean(pc_seen, "b0", ev)
        row = {"fit": d["fit_corruptions"], "eval": ev, "b0": b0, "restd": _corr_mean(pc_seen, "restd", ev)}
        for m in FIT_METHODS:
            s_, u_ = _corr_mean(pc_seen, m, ev), _corr_mean(d[pkey], m, ev)
            row[m] = {"seen": s_, "unseen": u_, "drop": s_ - u_,
                      "retained_gain": (u_ - b0) / (s_ - b0) if abs(s_ - b0) > 1e-6 else None}
        cross[p.stem.split("__", 1)[1]] = row
    out = {"dataset": args.dataset, "family": args.family, "metric": args.metric, "loo": loo, "cross": cross,
           "loo_mean": {m: {k: float(np.mean([r[m][k] for r in loo.values() if r[m][k] is not None]))
                            for k in ("seen", "unseen", "drop", "retained_gain")} for m in FIT_METHODS}
           if loo else {}}
    sfx = "" if args.metric == "acc" else f"_{args.metric}"
    (root / f"summary_{args.family}{sfx}.json").write_text(json.dumps(out, indent=1))
    f2 = lambda x: "  n/a" if x is None else f"{x:.2f}"
    print(f"{args.family}: corruption | b0  restd | LPR seen->unseen (retained) | ReStd-refit seen->unseen")
    for c, r in loo.items():
        rg = r["lpr"]["retained_gain"]
        print(f"  {c:26s} {r['b0']:.3f} {r['restd']:.3f} | {r['lpr']['seen']:.3f}->{r['lpr']['unseen']:.3f} "
              f"({f2(rg)}) | {r['restd_refit']['seen']:.3f}->{r['restd_refit']['unseen']:.3f}")
    for k, r in cross.items():
        print(f"  cross {k:20s} {r['b0']:.3f} {r['restd']:.3f} | {r['lpr']['seen']:.3f}->{r['lpr']['unseen']:.3f} "
              f"({f2(r['lpr']['retained_gain'])}) | {r['restd_refit']['seen']:.3f}->{r['restd_refit']['unseen']:.3f}")


if __name__ == "__main__":
    main()

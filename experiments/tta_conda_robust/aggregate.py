"""Stage 3 — harvest per-cell summaries → the arm-2 recovery table.

    python aggregate.py

Reads adapt/<cbm>/robust512/<method>/<corruption>_sev3/seed<s>/summary.json.
Writes:
    summary_cells.csv    one row per (cbm, method, corruption, seed)
    summary_table.csv    mean±std over seeds AND corruptions, per (cbm, method)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp_common as common  # noqa: E402


def main() -> None:
    rows = []
    for p in sorted((HERE / "adapt").rglob("summary.json")):
        d = json.loads(p.read_text())
        rows.append({k: d.get(k) for k in (
            "cbm", "arm", "method", "corruption", "severity", "seed", "K",
            "acc_stock_corrupt", "acc_adapted", "delta",
            "acc_stock_corrupt_full", "acc_adapted_full", "delta_full")})
    if not rows:
        print("no summaries found under adapt/ — run run_conda.py first"); return
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "summary_cells.csv", index=False)

    # Group by ARM as well as (cbm, method) — the full-vs-robust512 contrast is the
    # whole point, so the two arms must never be pooled. Report both the transductive
    # `delta` (CONDA protocol) and the inductive `delta_full` (50k diagnostic).
    metrics = ["acc_stock_corrupt", "acc_adapted", "delta", "delta_full"]
    per_seed = (df.groupby(["cbm", "arm", "method", "seed"])
                  [metrics].mean().reset_index())
    tab = (per_seed.groupby(["cbm", "arm", "method"])
             .agg(stock=("acc_stock_corrupt", "mean"),
                  adapted_mean=("acc_adapted", "mean"),
                  delta_mean=("delta", "mean"),
                  delta_std=("delta", "std"),
                  delta_full_mean=("delta_full", "mean"),
                  delta_full_std=("delta_full", "std"),
                  n_seeds=("seed", "nunique")).reset_index())
    tab.to_csv(HERE / "summary_table.csv", index=False)
    print(tab.to_string(index=False))
    print(f"\ncells={len(df)}  → summary_cells.csv / summary_table.csv")


if __name__ == "__main__":
    main()

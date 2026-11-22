"""Re-score the recovery conditions at FULL 50k per cell (evaluation refactor).

The published `eval/imagenet/<cond>/grid.parquet` numbers are n=1000/cell.
This driver replays every FIXED-at-eval condition over the cached full-50k
CLIP embeddings (`imagenet_c_propagation/<fam>_s<sev>/per_image/*.pt`, plus
the clean propagation cache), using the saved fitted artifacts via
`build_adapter` — no refitting, no GPU (precedent:
`recompute_clean_under_adaptation.py`).

Scope notes (author decisions 2026-09-09):
  - SAR is excluded: it adapts the ViT on raw images and cannot be replayed
    from caches; it stays at n=1000 with the scale noted in the table caption.
  - CONDA per-cell weights were fit transductively on n=1000; their 50k scores
    are the inductive diagnostic (same status as `delta_full` in
    `tta_conda_robust`) and are labelled so in the summary.

Modes:
    --cell-index N / SHARD_ID env   one cell, all conditions -> eval_full50k/imagenet/results/<cell>.json
    --aggregate                     -> grid_50k.parquet + summary_50k.json (with n=1000 drift check)
Restartable: existing per-cell jsons are skipped.

Partial re-score (2026-09-29, CR solver switch):
    --conditions b0,s2_v1,...   recompute ONLY these conditions and merge them
                                into the existing per-cell json (other conditions
                                are carried over untouched). Conditions whose old
                                value exists and that are not CR conditions (e.g.
                                b0) are drift-checked; |drift| is logged per cell
                                under `rescore_log`. Skip-if-done: a cell whose
                                rescore_log already covers the same tag is skipped.
    --rescore-tag TAG           label for the rescore_log entry (default
                                cr_relative_f64_20260929).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datasets.paths import CHECKPOINT_DIR  # noqa: E402
from cbm.dcbm.persistence import load_cbm_artifacts  # noqa: E402
from recovery.eval_grid import (  # noqa: E402
    CR_CONDITIONS, SUPPORTED_CONDITIONS, build_adapter, eval_cell_logits,
    recovery_provenance,
)

# Dataset via env (sbatch-friendly): EVAL_DATASET=cifar10 -> full-10k replay
# from experiments/cifar10_c_propagation caches; default = imagenet (full 50k).
DATASET = os.environ.get("EVAL_DATASET", "imagenet")
BASELINE_CKPT = f"{DATASET}_baseline"
OUT_DIR = HERE / "eval_full50k" / DATASET
RESULTS_DIR = OUT_DIR / "results"
PROP_DIR = REPO_ROOT / "experiments" / f"{DATASET}_c_propagation"
CHUNK = 4096

FAMILIES = [
    "motion_blur", "gaussian_noise", "jpeg_compression", "fog",
    "random_pixel_dropout", "salt_and_pepper", "sparse_random_occlusion",
    "patch_masking", "row_column_dropout", "structured_pixel_dropout",
]
SEVERITIES = [1, 2, 3, 4, 5]


def build_cells() -> list[tuple[str, int]]:
    return [("clean", 0)] + [(f, s) for f in FAMILIES for s in SEVERITIES]


def cell_tag(corruption: str, severity: int) -> str:
    return f"{corruption}_s{severity}"


def load_cell_emb(corruption: str, severity: int):
    """(clip_emb (N,512) f32, labels (N,) long) from the monolithic caches."""
    if corruption == "clean":
        base = CHECKPOINT_DIR / BASELINE_CKPT / "clean_propagation"
        emb = torch.load(base / "clip_emb.pt", map_location="cpu").float()
        labels = torch.load(base / "labels.pt", map_location="cpu").long()
        return emb, labels
    tag = cell_tag(corruption, severity)
    blob = torch.load(PROP_DIR / tag / "per_image" / f"{tag}.pt", map_location="cpu")
    emb = blob["clip_emb"].float()
    labels = blob["labels"].long()
    del blob  # drop concept_acts etc. before the forward passes
    return emb, labels


def process_cell(corruption: str, severity: int, conditions=None) -> dict:
    artifacts = load_cbm_artifacts(CHECKPOINT_DIR / BASELINE_CKPT, device="cpu")
    emb, labels = load_cell_emb(corruption, severity)

    out: dict = {}
    for cond in (conditions or SUPPORTED_CONDITIONS):
        t0 = time.time()
        adapter = build_adapter(cond, artifacts, dataset=DATASET,
                                experiments_root=REPO_ROOT / "experiments",
                                device="cpu", adapt_clean=True)
        adapter.prepare_cell(corruption, severity)
        chunks = [adapter.forward(c) for c in torch.split(emb, CHUNK)]
        logits = torch.cat(chunks, dim=0)
        m = eval_cell_logits(logits, labels, corruption=corruption, severity=severity)
        out[cond] = {"accuracy": m.accuracy, "top5_acc": m.top5_acc,
                     "loss_mean": m.loss_mean, "wall_s": round(time.time() - t0, 1)}
        print(f"  {cond:<32} acc={m.accuracy:.4f}  ({out[cond]['wall_s']}s)")
        del adapter, logits, chunks
    return {"corruption": corruption, "severity": severity,
            "n_eval": int(labels.shape[0]), "conditions": out}


def aggregate() -> None:
    cells = build_cells()
    missing = [cell_tag(c, s) for c, s in cells
               if not (RESULTS_DIR / f"{cell_tag(c, s)}.json").exists()]
    if missing:
        raise SystemExit(f"aggregate: {len(missing)} cell(s) missing, e.g. {missing[:5]}")

    rows = []
    for corruption, severity in cells:
        r = json.loads((RESULTS_DIR / f"{cell_tag(corruption, severity)}.json").read_text())
        for cond, m in r["conditions"].items():
            rows.append({"corruption": corruption, "severity": severity,
                         "n": r["n_eval"], "condition": cond,
                         "accuracy": m["accuracy"], "top5_acc": m["top5_acc"],
                         "loss_mean": m["loss_mean"]})
    df = pd.DataFrame(rows)
    df.to_parquet(OUT_DIR / "grid_50k.parquet", index=False)

    # Published n=1000 means for the drift check.
    def published_means(cond: str):
        p = HERE / "eval" / DATASET / cond / "grid.parquet"
        if not p.exists():
            return None, None
        g = pd.read_parquet(p)
        return (float(g[g.severity == 0].accuracy.mean()),
                float(g[g.severity > 0].accuracy.mean()))

    corr = df[df.severity > 0]
    b0_corr = float(corr[corr.condition == "b0"].accuracy.mean())
    per_cond = {}
    for cond in SUPPORTED_CONDITIONS:
        clean_acc = float(df[(df.severity == 0) & (df.condition == cond)].accuracy.mean())
        corr_acc = float(corr[corr.condition == cond].accuracy.mean())
        pub_clean, pub_corr = published_means(cond)
        per_cond[cond] = {
            "clean_50k": clean_acc, "corr_50k": corr_acc,
            "delta_pp_vs_b0_50k": round(100 * (corr_acc - b0_corr), 2),
            "clean_1k_published": pub_clean, "corr_1k_published": pub_corr,
            "drift_pp_corr_50k_minus_1k": (round(100 * (corr_acc - pub_corr), 2)
                                           if pub_corr is not None else None),
        }
    summary = {
        "experiment": "post_hoc_adaptation / eval_full50k",
        "protocol": "full-50k re-scoring of fixed-at-eval conditions from cached clip_emb; "
                    "saved artifacts, no refit, CPU. SAR excluded (adaptive on raw images, "
                    "stays n=1000). CONDA per-cell weights fit on n=1000 -> 50k scores are "
                    "the inductive diagnostic.",
        "dataset": DATASET, "n_cells": len(cells), "conditions": per_cond,
        "git_sha": _git_sha(),
        "recovery_provenance": recovery_provenance(REPO_ROOT / "experiments", DATASET),
        "rescore_tags": sorted({e["tag"] for c, s_ in cells for e in json.loads(
            (RESULTS_DIR / f"{cell_tag(c, s_)}.json").read_text()).get("rescore_log", [])}),
    }
    (OUT_DIR / "summary_50k.json").write_text(json.dumps(summary, indent=2))
    hdr = f"{'condition':<32} {'corr50k':>8} {'d_vs_b0':>8} {'corr1k':>8} {'drift':>7}"
    print(hdr); print("-" * len(hdr))
    for cond, v in per_cond.items():
        pub = f"{v['corr_1k_published']:.4f}" if v["corr_1k_published"] is not None else "  n/a "
        drift = f"{v['drift_pp_corr_50k_minus_1k']:+.2f}" if v["drift_pp_corr_50k_minus_1k"] is not None else "  n/a"
        print(f"{cond:<32} {v['corr_50k']:>8.4f} {v['delta_pp_vs_b0_50k']:>+8.2f} {pub:>8} {drift:>7}")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def rescore_cell(idx: int, cells, conds: list[str], tag: str) -> None:
    """Recompute `conds` for one cell and merge into its existing json."""
    if not 0 <= idx < len(cells):
        raise SystemExit(f"cell index {idx} out of range 0..{len(cells) - 1}")
    corruption, severity = cells[idx]
    out = RESULTS_DIR / f"{cell_tag(corruption, severity)}.json"
    if not out.exists():
        raise SystemExit(f"rescore needs an existing full cell json: {out}")
    old = json.loads(out.read_text())
    if any(e.get("tag") == tag for e in old.get("rescore_log", [])):
        print(f"skip (rescored '{tag}'): {out.name}")
        return
    t0 = time.time()
    print(f"[rescore {idx}] {cell_tag(corruption, severity)} conds={conds}")
    res = process_cell(corruption, severity, conditions=conds)
    assert res["n_eval"] == old["n_eval"], "n_eval changed"
    drift = {}
    for cond, m in res["conditions"].items():
        prev = old["conditions"].get(cond)
        if prev is not None:
            drift[cond] = {"acc_old": prev["accuracy"], "acc_new": m["accuracy"],
                           "delta_pp": round(100 * (m["accuracy"] - prev["accuracy"]), 4),
                           "sanity_check": cond not in CR_CONDITIONS}
        old["conditions"][cond] = m
    for cond, d in drift.items():
        if d["sanity_check"] and d["acc_old"] != d["acc_new"]:
            print(f"  !! SANITY DRIFT {cond}: {d['acc_old']} -> {d['acc_new']}")
    old.setdefault("rescore_log", []).append({
        "tag": tag, "conditions": conds, "git_sha": _git_sha(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "wall_seconds": round(time.time() - t0, 1), "drift": drift,
    })
    tmp = out.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(old, indent=2))
    tmp.replace(out)
    print(f"[rescore {idx}] done in {round(time.time() - t0, 1)}s -> {out.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-index", type=int, default=None,
                    help="one cell (else SHARD_ID env)")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--conditions", default=None,
                    help="comma list: recompute only these and merge into existing cell json")
    ap.add_argument("--rescore-tag", default="cr_relative_f64_20260929")
    ap.add_argument("--all-cells", action="store_true",
                    help="loop over every cell in this process (CPU single-job replay)")
    args = ap.parse_args()

    if args.aggregate:
        aggregate()
        return

    cells = build_cells()
    if args.conditions:
        conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
        bad = [c for c in conds if c not in SUPPORTED_CONDITIONS]
        if bad:
            raise SystemExit(f"unknown conditions {bad}")
        idxs = (range(len(cells)) if args.all_cells else
                [args.cell_index if args.cell_index is not None
                 else int(os.environ.get("SHARD_ID", -1))])
        for idx in idxs:
            rescore_cell(idx, cells, conds, args.rescore_tag)
        return

    idx = args.cell_index if args.cell_index is not None else int(os.environ.get("SHARD_ID", -1))
    if not 0 <= idx < len(cells):
        raise SystemExit(f"cell index {idx} out of range 0..{len(cells) - 1}")
    corruption, severity = cells[idx]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{cell_tag(corruption, severity)}.json"
    if out.exists():
        print(f"skip (exists): {out.name}")
        return
    t0 = time.time()
    print(f"[cell {idx}] {cell_tag(corruption, severity)}")
    res = process_cell(corruption, severity)
    res["git_sha"] = _git_sha()
    res["wall_seconds"] = round(time.time() - t0, 1)
    out.write_text(json.dumps(res, indent=2))
    print(f"[cell {idx}] done in {res['wall_seconds']}s -> {out.name}")


if __name__ == "__main__":
    main()

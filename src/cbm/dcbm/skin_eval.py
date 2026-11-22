"""DCBM RQ1 propagation + RQ3 ReStd + bootstrap CIs on Derm7pt / SkinCon (cache-only).

Inputs (no image forward — the corrupted CLIP z of every cell is already cached,
backbone-only and family-agnostic, same population as ZS/LP/CFM):
    clean z   $DCBM_REPO/data/Embeddings/images_<ds>_test_CLIP-ViT-B16.torch
    cells     experiments/<ds>_c_propagation/corrupted_test/<corr>_s<sev>.pt  (50)
    DCBM      data/checkpoints/<ds>_baseline[_seed{1,2}]/  (seed 0 = deployed)

RQ1: the stage metrics are produced by the SAME code path as cub_c_propagation
(`pipeline.propagate_corrupted_cell` -> MetricsSink rows clip_embedding /
concept_activation / prediction), driven with a shim whose "CLIP forward" returns
the cached corrupted z. Per-cell AUC / balanced acc are added on top.

RQ3 (ReStd only, small datasets): source-free per-cell re-standardization of the
head's input scaler, head untouched — identical to xfamily `restandardize`:
    a = softmax(z C^T/||C||^2);  a_std = (a - a.mean(0)) / (a.std(0) + 1e-6)
Applied to clean and to every cell (the ZS/LP/CFM summaries do the same).

CIs: 1000 bootstrap resamples over test images (seed 42), paired across cells:
clean AUC and mean-corrupted AUC (mean over the 50 cells), head and ReStd.

Outputs: experiments/<ds>_c_propagation/dcbm/{<corr>_s<sev>/..., summary.json}.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from corruptions.corruption_eval import resolve_corruptions
from cbm.dcbm import skin
from common.metrics_sink import MetricsSink
from datasets.paths import CHECKPOINT_DIR, EXPERIMENTS_DIR, REPO_ROOT
from cbm.dcbm.persistence import load_cbm_artifacts
from cbm.dcbm.pipeline import compare_clean_vs_corrupted, propagate, propagate_corrupted_cell
from common.runs import capture_context

SEVS = (1, 2, 3, 4, 5)
SEEDS = (0, 1, 2)
N_BOOT = 1000


def load_test(ds: str):
    blob = torch.load(skin.emb_file(ds, "test"), map_location="cpu", weights_only=False)
    ids = sorted(blob)
    z = torch.stack([blob[i][0].float() for i in ids])
    classes = sorted({blob[i][1] for i in ids})
    y = torch.tensor([classes.index(blob[i][1]) for i in ids])
    assert classes == skin.DATASETS[ds]["classes"], classes
    return ids, z, y


def ckpt(ds: str, s: int) -> Path:
    return CHECKPOINT_DIR / (f"{ds}_baseline" if s == 0 else f"{ds}_baseline_seed{s}")


def acts(z, art):
    C = art["centroids"].float()
    return torch.softmax((z.float() @ C.t()) / (C ** 2).sum(1), dim=1)


def head_logits(a_std, art):
    lin = art["linear_head"].linear
    return a_std @ lin.weight.detach().float().cpu().t() + lin.bias.detach().float().cpu()


def logits_head(z, art):
    sc = art["scaler"]
    a = acts(z, art)
    a_std = (a - torch.tensor(sc.mean_, dtype=torch.float32)) / torch.tensor(sc.scale_, dtype=torch.float32)
    return head_logits(a_std, art)


def logits_restd(z, art):
    a = acts(z, art)
    return head_logits((a - a.mean(0, keepdim=True)) / (a.std(0, keepdim=True) + 1e-6), art)


def _agg(cells: dict, corrs, key) -> dict:
    """cells[cell][key] -> {clean, sev1..5, mean_corrupt} of {acc, bal_acc, auc}."""
    ks = ("acc", "bal_acc", "auc")
    out = {"clean": cells["clean"][key]}
    for s in SEVS:
        out[f"sev{s}"] = {k: float(np.mean([cells[f"{c}_s{s}"][key][k] for c in corrs])) for k in ks}
    out["mean_corrupt"] = {k: float(np.mean([out[f"sev{s}"][k] for s in SEVS])) for k in ks}
    return out


def run(ds: str) -> dict:
    ds = skin.check(ds)
    t0 = time.time()
    root = EXPERIMENTS_DIR / f"{ds}_c_propagation"
    out_root = root / "dcbm"
    out_root.mkdir(parents=True, exist_ok=True)
    corrs = resolve_corruptions("combined")
    ids, Z, Y = load_test(ds)
    pos = {i: k for k, i in enumerate(ids)}
    arts = {s: load_cbm_artifacts(ckpt(ds, s)) for s in SEEDS if ckpt(ds, s).exists()}
    art0 = arts[0]
    man = art0["manifest"]

    # deployed forward reproduces the saved test accuracy exactly
    clean0 = propagate(Z, art0, device="cpu")
    acc0 = float((clean0["preds"] == Y).float().mean())
    assert abs(acc0 - man["test"]["acc"]) < 1e-6, (acc0, man["test"]["acc"])
    lh = logits_head(Z, art0)
    assert torch.allclose(lh, clean0["logits"], atol=1e-4)

    # load all cells once
    cellz = {}
    for c in corrs:
        for s in SEVS:
            b = torch.load(root / "corrupted_test" / f"{c}_s{s}.pt", map_location="cpu", weights_only=False)
            cellz[(c, s)] = (list(b["image_ids"]), b["clip_emb"].float())

    # ---------------- RQ1 stage metrics (deployed seed 0) ----------------
    for (c, s), (cids, cz) in cellz.items():
        cdir = out_root / f"{c}_s{s}"
        jl = cdir / "stage_metrics.jsonl"
        if jl.exists():
            continue
        cdir.mkdir(parents=True, exist_ok=True)
        idx = torch.tensor([pos[i] for i in cids])
        clean_sub = {k: clean0[k][idx] for k in ("clip_emb", "concept_acts", "preds")}
        clean_sub["labels"] = Y[idx]
        row = {i: k for k, i in enumerate(cids)}
        with MetricsSink(jl) as sink:
            sink.write("clean_baseline", {"dataset": ds, "n": len(cids), "clean_eval_accuracy": acc0,
                                          "manifest": man})
            propagate_corrupted_cell(
                dataset=ds, corruption=c, severity=s, image_ids=cids, clean_subset=clean_sub,
                artifacts=art0,
                clip_forward=lambda a: cz[torch.as_tensor(a, dtype=torch.long)],
                corrupt_fn=lambda b, _c, _s: np.array([row[i] for i in b]),
                sink=sink, device="cpu", per_image_dir=cdir / "per_image")

    # ---------------- head + ReStd metrics, all seeds ----------------
    cells: dict = {"clean": {}}
    for s_, art in arts.items():
        cells["clean"][f"head_seed{s_}"] = skin.metrics(logits_head(Z, art), Y)
        cells["clean"][f"restd_seed{s_}"] = skin.metrics(logits_restd(Z, art), Y)
    for (c, s), (cids, cz) in cellz.items():
        y = Y[[pos[i] for i in cids]]
        r = {}
        for s_, art in arts.items():
            r[f"head_seed{s_}"] = skin.metrics(logits_head(cz, art), y)
            r[f"restd_seed{s_}"] = skin.metrics(logits_restd(cz, art), y)
        cells[f"{c}_s{s}"] = r

    per_model = {m: _agg(cells, corrs, m) for m in cells["clean"]}
    three = {}
    for p in ("head", "restd"):
        ms = [per_model[f"{p}_seed{s_}"] for s_ in arts]
        three[p] = {key: {k: {"mean": float(np.mean([m[key][k] for m in ms])),
                              "std": float(np.std([m[key][k] for m in ms], ddof=1)) if len(ms) > 1 else 0.0}
                          for k in ("acc", "bal_acc", "auc")} for key in ms[0]}

    # ---------------- RQ1 aggregate (seed 0) ----------------
    by_cell = {}
    for c in corrs:
        for s in SEVS:
            by_cell.update(compare_clean_vs_corrupted(out_root / f"{c}_s{s}" / "stage_metrics.jsonl"))
            m = cells[f"{c}_s{s}"]["head_seed0"]
            by_cell[f"{ds}|{c}|{s}"].update({"auc": m["auc"], "bal_acc": m["bal_acc"]})
    rq1_keys = ["cosine_drift_mean", "top5_jaccard_mean", "argmax_shift_fraction", "spearman_rho_mean",
                "accuracy", "prediction_shifts_vs_clean", "auc", "bal_acc", "kl_divergence_mean"]
    rq1_by_sev = {f"sev{s}": {k: float(np.mean([by_cell[f"{ds}|{c}|{s}"][k] for c in corrs])) for k in rq1_keys}
                  for s in SEVS}
    for s in SEVS:
        rq1_by_sev[f"sev{s}"]["pred_shift_frac"] = rq1_by_sev[f"sev{s}"]["prediction_shifts_vs_clean"] / len(ids)
    rq1_by_corr = {c: {k: float(np.mean([by_cell[f"{ds}|{c}|{s}"][k] for s in SEVS])) for k in rq1_keys}
                   for c in corrs}

    # ---------------- bootstrap CIs (seed 0) ----------------
    rng = np.random.default_rng(42)
    n = len(ids)
    yv = Y.numpy()
    def p1(lg):
        return lg.softmax(1)[:, 1].numpy()
    sc_clean = {"head": p1(logits_head(Z, art0)), "restd": p1(logits_restd(Z, art0))}
    sc_cells = {"head": [], "restd": []}
    for (c, s), (cids, cz) in cellz.items():
        order = np.argsort([pos[i] for i in cids])       # align cell rows to test order
        assert [pos[i] for i in np.array(cids)[order]] == list(range(n)), "cell != full test set"
        sc_cells["head"].append(p1(logits_head(cz, art0))[order])
        sc_cells["restd"].append(p1(logits_restd(cz, art0))[order])
    boots = {f"{p}_{w}": [] for p in ("head", "restd") for w in ("clean", "mean_corrupt")}
    for _ in range(N_BOOT):
        b = rng.integers(0, n, n)
        if len(np.unique(yv[b])) < 2:
            continue
        for p in ("head", "restd"):
            boots[f"{p}_clean"].append(roc_auc_score(yv[b], sc_clean[p][b]))
            boots[f"{p}_mean_corrupt"].append(np.mean([roc_auc_score(yv[b], sc[b]) for sc in sc_cells[p]]))
    boots["restd_minus_head_mean_corrupt"] = list(np.array(boots["restd_mean_corrupt"]) - np.array(boots["head_mean_corrupt"]))
    boots["head_clean_minus_mean_corrupt"] = list(np.array(boots["head_clean"]) - np.array(boots["head_mean_corrupt"]))
    point = {"head_clean": per_model["head_seed0"]["clean"]["auc"],
             "head_mean_corrupt": per_model["head_seed0"]["mean_corrupt"]["auc"],
             "restd_clean": per_model["restd_seed0"]["clean"]["auc"],
             "restd_mean_corrupt": per_model["restd_seed0"]["mean_corrupt"]["auc"]}
    point["restd_minus_head_mean_corrupt"] = point["restd_mean_corrupt"] - point["head_mean_corrupt"]
    point["head_clean_minus_mean_corrupt"] = point["head_clean"] - point["head_mean_corrupt"]
    ci = {k: {"point": point[k], "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)),
              "n_boot": len(v)} for k, v in boots.items()}

    summary = {
        "dataset": ds, "family": "dcbm", "n_test": n, "n_cells": len(cellz), "corruptions": corrs,
        "checkpoint": str(ckpt(ds, 0)), "n_clusters": int(art0["centroids"].shape[0]),
        "context": capture_context(REPO_ROOT),
        "headline": {"head": per_model["head_seed0"], "restd": per_model["restd_seed0"]},
        "three_seed": three,
        "rq1_by_severity": rq1_by_sev, "rq1_by_corruption": rq1_by_corr, "rq1_by_cell": by_cell,
        "bootstrap_ci_auc": ci, "per_model": per_model, "per_cell": cells,
        "restd_definition": "xfamily restandardize on post-softmax concept acts; per-cell (mu,sigma), head untouched",
        "seconds": round(time.time() - t0, 1),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"[done] {out_root / 'summary.json'} ({summary['seconds']}s)")
    return summary

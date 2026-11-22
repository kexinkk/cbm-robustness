"""DCBM baseline for Derm7pt / SkinCon: K x (lambda, lr) sweep -> best by val AUC -> 3 seeds.

Same three-step protocol as cub_baseline/imagenet_baseline (thesis ch03
reproduction protocol), with two binary-task deltas:
  * selection metric = **val AUC** (Derm7pt 25 % / SkinCon 15 % positive), not val acc;
  * K grid restricted to K << crop pool (degeneracy gate, ) — the grid
    is set per dataset in config.yaml from the measured pool.

Everything model-side is the unedited upstream CBM (via dcbm.skin.SkinCBM): K-means
(random_state 42, bank frozen across seeds), median/medoid centroids, softmax
projection, StandardScaler, Adam + CE + L1 linear probe, bs 32, 200 epochs.

Artifacts: seed 0 (deployed) -> data/checkpoints/<ds>_baseline/, seeds 1,2 ->
data/checkpoints/<ds>_baseline_seed{s}/ (persistence.save_cbm_artifacts schema).
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from cbm.dcbm import skin
from datasets.paths import CHECKPOINT_DIR, REPO_ROOT
from common.runs import capture_context
from common.seeding import set_all_seeds


def _bank_stats(cbm) -> dict:
    sizes = np.array([len(v) for v in cbm.clustered_concepts_all.values()])
    return {"pool": int(cbm.image_segments.shape[0]), "K_eff": int(len(sizes)),
            "cluster_size_min": int(sizes.min()), "cluster_size_median": float(np.median(sizes)),
            "cluster_size_max": int(sizes.max()), "n_singletons": int((sizes == 1).sum()),
            "frac_singletons": float((sizes == 1).mean())}


def _eval(cbm, X, y1h, device) -> dict:
    cbm.model.eval()
    with torch.no_grad():
        logits = cbm.model(torch.tensor(X, dtype=torch.float32, device=device)).cpu()
    return skin.metrics(logits, torch.tensor(np.asarray(y1h).argmax(1)))


def train_eval(cfg: dict, *, seed: int, K: int, lam: float, lr: float):
    dev = cfg["device"] if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    cbm = skin.build_skin_cbm(cfg["dataset"], seed=seed, device=dev)
    cbm.load_concepts(segment_path=str(skin.SEG_DIR) + "/", segmentation_technique="SAM2",
                      concept_name=None, selected_image_concepts=str(skin.EMB_DIR / "subsets"),
                      concept_per_class=cfg["concept_per_class"], crop=False)
    pool = int(cbm.image_segments.shape[0])
    if K > pool * cfg.get("max_k_over_pool", 0.25):
        raise ValueError(f"degeneracy gate: K={K} > {cfg.get('max_k_over_pool', 0.25)} x pool={pool}")
    cbm.cluster_image_concepts(clustering_method=cfg["cluster_method"], n_clusters=K)
    cbm.centroid_concepts(centroid_method=cfg["centroid_method"])
    cbm.preprocess_data(type_="standard", label_type=cfg["one_hot"])
    set_all_seeds(seed)
    cbm.train(num_epochs=cfg["epochs"], lambda_1=lam, lr=lr, device=dev,
              batch_size=cfg["batch_size"], project="skin", to_print=False,
              early_stopping_patience=None, one_hot=cfg["one_hot"], use_wandb=False)
    return cbm, {"seed": seed, "n_clusters": K, "lambda_1": lam, "lr": lr,
                 "bank": _bank_stats(cbm),
                 "val": _eval(cbm, cbm.X_val, cbm.y_val, dev),
                 "test": _eval(cbm, cbm.X_test, cbm.y_test, dev),
                 "seconds": round(time.time() - t0, 1)}


def _jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def run(cfg: dict, here: Path, phase: str) -> int:
    ds = skin.check(cfg["dataset"])
    sweep_f, seeds_f = here / "dcbm_sweep.jsonl", here / "dcbm_seeds.jsonl"

    if phase in ("sweep", "all"):
        done = {(r["n_clusters"], r["lambda_1"], r["lr"]) for r in _jl(sweep_f)}
        for K in cfg["sweep"]["n_clusters"]:
            for lam, lr in cfg["sweep"]["lambda_lr_pairs"]:
                if (K, lam, lr) in done:
                    continue
                try:
                    _, row = train_eval(cfg, seed=int(cfg["replication_seeds"][0]), K=K, lam=lam, lr=lr)
                except ValueError as e:
                    print(f"[sweep] K={K} skipped: {e}", flush=True)
                    with sweep_f.open("a") as f:
                        f.write(json.dumps({"n_clusters": K, "lambda_1": lam, "lr": lr, "error": str(e)}) + "\n")
                    continue
                print(f"[sweep] K={K} lam={lam} lr={lr} val_auc={row['val']['auc']:.4f} "
                      f"test_auc={row['test']['auc']:.4f} pool={row['bank']['pool']} "
                      f"singletons={row['bank']['n_singletons']}", flush=True)
                with sweep_f.open("a") as f:
                    f.write(json.dumps(row) + "\n")

    if phase in ("replicate", "all"):
        rows = [r for r in _jl(sweep_f) if "error" not in r]
        best = max(rows, key=lambda r: (r["val"][cfg["select_metric"]], r["val"]["bal_acc"]))
        print(f"[best] K={best['n_clusters']} lam={best['lambda_1']} lr={best['lr']} "
              f"val_auc={best['val']['auc']:.4f}", flush=True)
        seed_rows = []
        if seeds_f.exists():
            seeds_f.unlink()
        for s in cfg["replication_seeds"]:
            from cbm.dcbm.persistence import save_cbm_artifacts
            cbm, row = train_eval(cfg, seed=int(s), K=best["n_clusters"],
                                  lam=best["lambda_1"], lr=best["lr"])
            out = CHECKPOINT_DIR / (f"{ds}_baseline" if int(s) == 0 else f"{ds}_baseline_seed{s}")
            save_cbm_artifacts(cbm, out, manifest={
                "n_clusters": best["n_clusters"], "lambda_1": best["lambda_1"], "lr": best["lr"],
                "seed": int(s), "val": row["val"], "test": row["test"],
                "test_accuracy": row["test"]["acc"], "model_name": skin.MODEL_TAG,
                "select_metric": cfg["select_metric"], "classes": skin.DATASETS[ds]["classes"]})
            row["checkpoint"] = str(out.relative_to(REPO_ROOT)) if out.is_relative_to(REPO_ROOT) else str(out)
            seed_rows.append(row)
            with seeds_f.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[seed={s}] test auc={row['test']['auc']:.4f} bal={row['test']['bal_acc']:.4f} "
                  f"acc={row['test']['acc']:.4f}", flush=True)

        def ms(split, k):
            v = [r[split][k] for r in seed_rows]
            return {"mean": statistics.mean(v), "std": statistics.stdev(v) if len(v) > 1 else 0.0,
                    "values": v}

        summ = {
            "dataset": ds, "family": "dcbm", "config": cfg,
            "context": capture_context(REPO_ROOT),
            "best_sweep_cell": {k: best[k] for k in ("n_clusters", "lambda_1", "lr", "val", "test", "bank")},
            "deployed_seed0": {"val": seed_rows[0]["val"], "test": seed_rows[0]["test"],
                               "checkpoint": seed_rows[0]["checkpoint"]},
            "replication": {"seeds": cfg["replication_seeds"],
                            **{f"{sp}_{k}": ms(sp, k) for sp in ("val", "test")
                               for k in ("auc", "bal_acc", "acc")}},
            "lp_reference_clean_auc": cfg.get("lp_reference_clean_auc"),
            "sweep_rows": _jl(sweep_f),
        }
        (here / "dcbm_summary.json").write_text(json.dumps(summ, indent=2, default=str))
        print(f"[summary] {here / 'dcbm_summary.json'}")
    return 0

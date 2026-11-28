#!/usr/bin/env python
"""Rented-GPU-instance variant of run.py --phase train: same recipe, no upstream DCBM fork needed.

Replicates what run.py gets from the upstream `CBM` object (utils/dcbm.py) with the
cached embedding stacks the instance already holds:
  data            data/lfcbm/imagenet/stack_{train,val}.pt  (fp16 stack of the upstream
                  images_ImageNet_{train,val} dicts, sorted ids; see lfcbm/core.py)
                  test = checkpoints/imagenet_baseline/clean_propagation (fp32)
  preprocess      softmax_K(z.C^T / ||C||^2) in batches of 1000, StandardScaler fit on
                  train (upstream preprocess_module / preprocess_data type_="standard")
  labels          one-hot over sorted wnids (upstream OneHotEncoder == sorted categories;
                  verified identical to clean_propagation/labels.pt on the instance)
  train           run.py::_train_resumable (byte-faithful upstream CBM.train)
  evaluate        upstream CBM.evaluate replicated on a tiny shim object
Only deviation from the cluster runs: train/val embeddings pass through fp16 once.

Outputs runs_vast/<arm>_seed<seed>.pt in run.py's record format; `--phase eval`
scores them with run.py::run_eval into eval_results_vast.jsonl. Version 1, 2026-11-23.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent


def _load_sibling_run():
    """Import this directory's run.py under a unique module name (no `run` clash)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("dcbm_deployed_retrain_run", HERE / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load_sibling_run()
from cbm.dcbm.bridge import evaluate_split             # noqa: E402
from cbm.lfcbm.core import load_emb_split              # noqa: E402
from loaders.paths import CHECKPOINT_DIR                   # noqa: E402
from cbm.dcbm.persistence import load_cbm_artifacts         # noqa: E402

RUNS_DIR = HERE / "runs_vast"
EVAL_F = HERE / "eval_results_vast.jsonl"


class _Shim:
    """The attributes run.py::_train_resumable / evaluate_split read off a CBM."""

    def __init__(self):
        self.model = None
        self.criterion = None

    def evaluate(self, data_loader, device, one_hot=False):       # upstream CBM.evaluate
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in data_loader:
                bx, by = bx.to(device), by.to(device)
                out = self.model(bx)
                total_loss += self.criterion(out, by).item() * bx.size(0)
                _, pred = torch.max(out, 1)
                true = torch.max(by, 1)[1] if not one_hot else by
                total += bx.size(0)
                correct += (pred == true).sum().item()
        return total_loss / total, 100 * correct / total


def _acts(X: torch.Tensor, bank: torch.Tensor, device: str) -> np.ndarray:
    C = bank.to(device, torch.float32)
    nsq = (torch.norm(C, dim=1, keepdim=True) ** 2).T
    out = []
    for i in range(0, len(X), 1000):
        b = X[i:i + 1000].to(device, torch.float32)
        out.append(torch.softmax((b @ C.T) / nsq, dim=1).cpu().numpy())
    return np.vstack(out)


def _context() -> dict:
    try:
        from common.runs import capture_context
        return capture_context(R.REPO)
    except Exception as e:                                         # no git on the instance
        return {"note": f"capture_context unavailable: {e}", "host": os.uname().nodename}


def run_train(cfg: dict, arm: str, seed: int) -> None:
    RUNS_DIR.mkdir(exist_ok=True)
    out = RUNS_DIR / f"{arm}_seed{seed}.pt"
    if out.exists():
        print(f"skip: {out} exists")
        return
    device = cfg["device"]
    t0 = time.time()
    art = load_cbm_artifacts(CHECKPOINT_DIR / cfg["checkpoint"])
    C = art["centroids"].float()
    bank_np, ids = R.resolve_bank(arm, seed, C, cfg["sev"])
    bank = torch.as_tensor(bank_np)
    print(f"arm={arm} seed={seed}: bank {tuple(bank.shape)} from reference {tuple(C.shape)}")

    _, Xtr, ytr, classes = load_emb_split("imagenet", "train")
    _, Xva, yva, cva = load_emb_split("imagenet", "val")
    assert cva == classes and len(classes) == 1000
    cdir = CHECKPOINT_DIR / cfg["checkpoint"] / "clean_propagation"
    Xte = torch.load(cdir / "clip_emb.pt", map_location="cpu").float()
    yte = torch.load(cdir / "labels.pt", map_location="cpu").long()
    print(f"embeddings loaded: train {tuple(Xtr.shape)} val {tuple(Xva.shape)} "
          f"test {tuple(Xte.shape)} ({time.time() - t0:.0f}s)", flush=True)

    cbm = _Shim()
    a_tr = _acts(Xtr, bank, device)
    cbm.scaler = StandardScaler().fit(a_tr)
    cbm.X_train = cbm.scaler.transform(a_tr); del a_tr
    cbm.X_val = cbm.scaler.transform(_acts(Xva, bank, device))
    cbm.X_test = cbm.scaler.transform(_acts(Xte, bank, device))
    eye = np.eye(len(classes), dtype=np.float64)
    cbm.y_train, cbm.y_val, cbm.y_test = eye[ytr.numpy()], eye[yva.numpy()], eye[yte.numpy()]
    del Xtr, Xva
    t_pre = time.time()
    print(f"preprocess (softmax acts + scaler) in {t_pre - t0:.0f}s total setup", flush=True)

    model = R._train_resumable(cbm, cfg, seed, RUNS_DIR / f"{arm}_seed{seed}.train_ckpt.pt", None)
    assert model is not None
    t_train = time.time()
    val = evaluate_split(cbm, cbm.X_val, cbm.y_val, device=device,
                         batch_size=cfg["batch_size"], one_hot=cfg["one_hot"])
    test = evaluate_split(cbm, cbm.X_test, cbm.y_test, device=device,
                          batch_size=cfg["batch_size"], one_hot=cfg["one_hot"])
    rec = {
        "arm": arm, "seed": seed,
        "keep_ids": np.asarray(ids, dtype=np.int64), "native_bank": None,
        "head_state": {k: v.cpu() for k, v in cbm.model.state_dict().items()},
        "scaler": cbm.scaler,
        "clean_val": val["accuracy"], "clean_test": test["accuracy"],
        "config": {k: cfg[k] for k in ("epochs", "batch_size", "lambda_1", "lr", "checkpoint")},
        "context": {**_context(), "runner": "run_vast.py", "train_emb": "stack fp16"},
        "timing_seconds": {"preprocess": t_pre - t0, "train": t_train - t_pre,
                           "total": time.time() - t0},
    }
    torch.save(rec, out)
    (RUNS_DIR / f"{arm}_seed{seed}.train_ckpt.pt").unlink(missing_ok=True)
    print(f"done: {out}  clean_val={val['accuracy']:.4f}  clean_test={test['accuracy']:.4f}  "
          f"({rec['timing_seconds']['train']:.0f}s train)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", required=True, choices=["train", "eval"])
    p.add_argument("--arm")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    cfg = R.load_config()
    if a.phase == "train":
        run_train(cfg, a.arm, a.seed)
    else:
        R.RUNS_DIR, R.EVAL_F = RUNS_DIR, EVAL_F
        R.run_eval(cfg)


if __name__ == "__main__":
    main()

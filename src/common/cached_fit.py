"""Checkpointable linear-head training on cached concept-activation features.

Splits the one-time bank-build/preprocess (KMeans + projection, ~7 min for
K=2048 ImageNet) from the resumable linear-head training, so a long fit
(e.g. 150 epochs) survives gpu_a100_short 30-min windows without re-paying
the preprocess each segment. The earlier 120-epoch chain failed precisely
because it had neither split nor checkpoint: every segment redid preprocess +
trained from scratch and timed out before writing anything (jobs 5075624-28).

Design: ONE frozen bank (built at the sweep seed), its projected features
cached once; the 3 replication seeds become *linear-head* seeds trained on
those same features. The reported variance is head-training reproducibility of
the one deployed bank (decision: single-frozen-bank, 2026-06-19).

Faithful to upstream ``CBM.train`` (DCBM/utils/dcbm.py:884-1090):
  * model      = ``persistence.LinearProbe`` (single ``nn.Linear``)
  * optimizer  = ``Adam(lr=lr)``
  * loss       = soft-target CE + ``lambda_1 * ||linear.weight||_1``
                 (soft CE on hard one-hot == ``F.cross_entropy`` on indices)
  * batching   = ``batch_size``, ``shuffle=True``
  * selection  = lowest-val-loss checkpoint (snapshot of the best epoch),
                 evaluated on val + test at the end.

Selection note: upstream ``CBM.train`` *intends* best-val-loss selection
(``best_model_weights = model.state_dict()`` at the val-loss minimum) but
``state_dict()`` aliases the live parameter tensors, so in-place optimizer
updates mutate it and ``load_state_dict`` at the end reloads the final/early-
stop epoch — effectively last-epoch. We realize the intended behaviour by
cloning the best epoch's weights (``_snapshot``); the snapshot survives the
checkpoint/resume boundary via the ``best_*`` ckpt fields.

Seeding matches ``run.train_and_evaluate``: ``set_all_seeds(head_seed)``
immediately before the ``LinearProbe`` is constructed, so head_seed=0 here
reproduces the seed-0 replicate exactly at the same epoch count. On resume the
full RNG state is restored from the checkpoint *after* model construction, so a
resumed run continues bit-identically to an uninterrupted one.
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, TensorDataset

from cbm.dcbm.persistence import LinearProbe
from common.seeding import set_all_seeds

_ARRAYS = ("X_train", "X_val", "X_test", "y_train", "y_val", "y_test")
_CENTROIDS = "centroids.pt"
_SCALER = "scaler.pkl"


# --------------------------- feature cache ---------------------------

def _arr_path(cache_dir: Path, name: str) -> Path:
    return Path(cache_dir) / f"{name}.npy"


def features_cached(cache_dir: Path) -> bool:
    cache_dir = Path(cache_dir)
    return (
        all(_arr_path(cache_dir, n).exists() for n in _ARRAYS)
        and (cache_dir / _CENTROIDS).exists()
        and (cache_dir / _SCALER).exists()
    )


def save_feature_cache(cbm, cache_dir: Path) -> Path:
    """Persist the post-preprocess CBM state needed for cached head fitting.

    ``y_*`` are stored as int class indices (argmax of the one-hot), 1000x
    smaller than the one-hot matrix and loss-equivalent under cross-entropy.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(_arr_path(cache_dir, "X_train"), np.asarray(cbm.X_train, dtype=np.float32))
    np.save(_arr_path(cache_dir, "X_val"), np.asarray(cbm.X_val, dtype=np.float32))
    np.save(_arr_path(cache_dir, "X_test"), np.asarray(cbm.X_test, dtype=np.float32))
    np.save(_arr_path(cache_dir, "y_train"), np.asarray(cbm.y_train).argmax(1).astype(np.int64))
    np.save(_arr_path(cache_dir, "y_val"), np.asarray(cbm.y_val).argmax(1).astype(np.int64))
    np.save(_arr_path(cache_dir, "y_test"), np.asarray(cbm.y_test).argmax(1).astype(np.int64))
    torch.save(torch.as_tensor(cbm.clustered_concepts, dtype=torch.float32), cache_dir / _CENTROIDS)
    with open(cache_dir / _SCALER, "wb") as f:
        pickle.dump(cbm.scaler, f)
    return cache_dir


def load_feature_cache(cache_dir: Path) -> dict:
    cache_dir = Path(cache_dir)
    out = {n: np.load(_arr_path(cache_dir, n)) for n in _ARRAYS}
    out["centroids"] = torch.load(cache_dir / _CENTROIDS, map_location="cpu")
    with open(cache_dir / _SCALER, "rb") as f:
        out["scaler"] = pickle.load(f)
    return out


# --------------------------- training ---------------------------

def _evaluate(model, X: np.ndarray, y_idx: np.ndarray, *, device: str, batch_size: int) -> dict:
    """Mirror CBM.evaluate: mean CE loss (no L1) + top-1 accuracy as a fraction."""
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.as_tensor(X, dtype=torch.float32),
                      torch.as_tensor(y_idx, dtype=torch.long)),
        batch_size=batch_size, shuffle=False,
    )
    total = correct = 0
    loss_sum = 0.0
    with torch.no_grad():
        for bx, by in loader:
            bx = bx.to(device); by = by.to(device)
            out = model(bx)
            loss_sum += F.cross_entropy(out, by).item() * bx.size(0)
            correct += (out.argmax(1) == by).sum().item()
            total += bx.size(0)
    return {"loss": loss_sum / total, "accuracy": correct / total}


def _snapshot(model) -> dict:
    """Detached CPU clone of the model weights — a true point-in-time snapshot,
    immune to subsequent in-place optimizer updates (unlike ``state_dict()``)."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _save_ckpt(
    path: Path, model, optimizer, epoch: int,
    *, best_val_loss: float, best_state: dict, best_epoch: int,
) -> None:
    state = {
        "model": model.state_dict(),
        "optim": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "best_state": best_state,
        "best_epoch": best_epoch,
        "torch_rng": torch.get_rng_state(),
        "np_rng": np.random.get_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp = Path(path).with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # atomic — a kill mid-write can't corrupt the resume point


def fit_head_cached(
    cache: dict,
    *,
    head_seed: int,
    lr: float,
    lambda_1: float,
    target_epochs: int,
    batch_size: int,
    device: str,
    ckpt_path: Path,
    ckpt_every: int = 10,
    time_budget_s: float | None = None,
) -> tuple[str, dict | None]:
    """Train (or resume) one linear head to ``target_epochs``.

    Returns ``("done", {"model","val","test","epochs"})`` when the target is
    reached this call, or ``("partial", None)`` if it checkpointed and exited
    early on the time budget (an afterany successor resumes from the ckpt).
    """
    ckpt_path = Path(ckpt_path)
    X = cache["X_train"]
    y = cache["y_train"]
    input_dim = int(X.shape[1])
    n_classes = int(y.max()) + 1
    resume = ckpt_path.exists()

    if not resume:
        set_all_seeds(head_seed)  # seed the LinearProbe init (faithful to train_and_evaluate)
    model = LinearProbe(input_dim, n_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    start_epoch = 0
    best_val_loss = float("inf")
    best_state = _snapshot(model)
    best_epoch = 0
    if resume:
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optim"])
        start_epoch = int(ck["epoch"])
        best_val_loss = float(ck.get("best_val_loss", float("inf")))
        best_state = ck.get("best_state") or _snapshot(model)
        best_epoch = int(ck.get("best_epoch", 0))
        torch.set_rng_state(ck["torch_rng"].cpu() if torch.is_tensor(ck["torch_rng"]) else ck["torch_rng"])
        np.random.set_state(ck["np_rng"])
        if torch.cuda.is_available() and ck.get("cuda_rng") is not None:
            # map_location=device moved these onto the GPU; set_rng_state_all
            # requires CPU ByteTensors, so force each back to CPU.
            torch.cuda.set_rng_state_all(
                [s.cpu() if torch.is_tensor(s) else s for s in ck["cuda_rng"]]
            )
        print(f"[fit_cached] seed={head_seed} resumed at epoch {start_epoch}/{target_epochs}", flush=True)

    Xtr = torch.as_tensor(X, dtype=torch.float32).to(device)
    ytr = torch.as_tensor(y, dtype=torch.long).to(device)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True)

    t0 = time.time()
    for epoch in range(start_epoch, target_epochs):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = F.cross_entropy(out, by) + lambda_1 * torch.norm(model.linear.weight, p=1)
            loss.backward()
            optimizer.step()
        done = epoch + 1
        # Select the lowest-val-loss epoch (mean CE, no L1 — matches _evaluate /
        # upstream CBM.evaluate). Eval uses shuffle=False under no_grad, so it
        # consumes no RNG and the train stream stays bit-identical on resume.
        epoch_val_loss = _evaluate(
            model, cache["X_val"], cache["y_val"], device=device, batch_size=batch_size
        )["loss"]
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_state = _snapshot(model)
            best_epoch = done
        if done % ckpt_every == 0 or done == target_epochs:
            _save_ckpt(ckpt_path, model, optimizer, done,
                       best_val_loss=best_val_loss, best_state=best_state, best_epoch=best_epoch)
        if time_budget_s is not None and done < target_epochs and (time.time() - t0) > time_budget_s:
            _save_ckpt(ckpt_path, model, optimizer, done,
                       best_val_loss=best_val_loss, best_state=best_state, best_epoch=best_epoch)
            print(f"[fit_cached] seed={head_seed} time budget hit at epoch {done}; checkpointed", flush=True)
            return "partial", None

    # Report the best-val-loss snapshot, not the final epoch.
    model.load_state_dict(best_state)
    val = _evaluate(model, cache["X_val"], cache["y_val"], device=device, batch_size=batch_size)
    test = _evaluate(model, cache["X_test"], cache["y_test"], device=device, batch_size=batch_size)
    print(f"[fit_cached] seed={head_seed} best epoch {best_epoch}/{target_epochs} "
          f"val_loss={best_val_loss:.4f} val_acc={val['accuracy']:.4f} test_acc={test['accuracy']:.4f}",
          flush=True)
    return "done", {"model": model, "val": val, "test": test,
                    "epochs": target_epochs, "best_epoch": best_epoch}


def save_bank_artifacts(model, cache: dict, out_dir: Path, *, manifest: dict) -> Path:
    """Write the deployed frozen-bank artifacts (same layout as
    ``persistence.save_cbm_artifacts``) without needing a live CBM."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "linear_head.pt")
    centroids = torch.as_tensor(cache["centroids"], dtype=torch.float32)
    torch.save(centroids, out / _CENTROIDS)
    with open(out / _SCALER, "wb") as f:
        pickle.dump(cache["scaler"], f)
    facts = {
        "n_clusters": int(centroids.shape[0]),
        "clip_dim": int(centroids.shape[1]),
        "num_classes": int(model.linear.weight.shape[0]),
    }
    with open(out / "manifest.json", "w") as f:
        json.dump({**manifest, **facts}, f, indent=2)
    return out

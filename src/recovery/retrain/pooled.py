"""Phase 5 S3-V1 — corruption-agnostic single-head retrain.

Training data: pooled `D_clean ∪ ⋃_c D_corrupt^{(c, sev=k)}` from the
per-image activation cache produced by `pair_gen`.

+ §2.3.

Two retraining methods (selected via `config.head_retrain.method`):

  * `logistic_regression` (default): closed-form sklearn `LogisticRegression`
    on the scaler-transformed activations. Cold-start; no warm-init from the
    Phase-1 baseline. Fast (~30 s/dataset) and deterministic.
  * `short_sgd`: warm-start short SGD over the existing `LinearProbe` head.
    Preserves the Phase-1 baseline more gracefully; slightly more nuanced
    optimisation knobs. Useful when the closed-form regularisation feels
    too strong/weak.

Severity-extrapolation entry point (§2.3) uses the same training-set loader
with `train_severities=[3]` and the same retrain — eval grid then sweeps
across sev∈{1..5} cells using the retrained head.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn

from cbm.dcbm.persistence import LinearProbe


# Lustre per-file open overhead dominates serial torch.load. A small thread
# pool overlaps the syscalls (the GIL is released during the read). Tune via
# DCBM_LOAD_WORKERS; default 16 covers the typical Lustre OST count without
# starving CPU on the head node.
_LOAD_WORKERS = int(os.environ.get("DCBM_LOAD_WORKERS", "16"))


# =============================================================================
# Pair-cache loader — joins clean + corrupted activations by image_id
# =============================================================================
@dataclass
class PoolDataset:
    """In-memory pooled training set for S3 retrain.

    `X` is post-softmax concept activations (already K-dim, NOT scaler-transformed).
    `y` is class index. `source` tags each row's origin ("clean" or
    "<corruption>_sev<s>") for diagnostics.
    """
    X: torch.Tensor          # (N, K)
    y: torch.Tensor          # (N,) long
    source: list[str]        # length N — "clean" / "<corruption>_sev<s>"
    image_ids: list[str]     # length N


def _load_one_pt(p: Path) -> tuple[torch.Tensor, int | None] | None:
    """Load one .pt → (a, y|None). Clones `a` to detach from the (~1024×K)
    chunk storage the upstream pair_gen accidentally serialized — without
    the clone each per-image file balloons to ~880 KB (cifar) / ~8.4 MB
    (imagenet), OOM-ing the loader on imagenet.

    Returns None for files that fail to load (truncated / corrupt pair-gen
    artefacts from interrupted SLURM jobs). Caller drops Nones + their ids.
    """
    try:
        d = torch.load(p, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, EOFError) as e:
        print(f"  [loader] skip corrupt: {p.name} ({type(e).__name__}: {e})")
        return None
    a = d["a"].clone().detach().contiguous()
    y = int(d["y"]) if "y" in d else None
    return a, y


def _load_cell_dir(cell_dir: Path) -> tuple[torch.Tensor, torch.Tensor | None, list[str]]:
    """Read one per-cell directory of .pt files → (X, y or None, image_ids).

    Clean cells include `y`; corrupted cells do not (y joined from clean by id).
    Uses a thread pool to overlap Lustre per-file open overhead — serial loads
    of 50k+ tiny .pt files dominate wall time on PFS otherwise.

    Caches a monolithic `<cell_dir>.cached.pt` on first successful load so
    repeat loads (across per-family heads, severity-extrapolation, etc.) skip
    the per-image Lustre walk entirely. Set DCBM_DISABLE_CELL_CACHE=1 to bypass.
    """
    cached = cell_dir.parent / f"{cell_dir.name}.cached.pt"
    use_cache = os.environ.get("DCBM_DISABLE_CELL_CACHE", "0") != "1"
    if use_cache and cached.exists():
        blob = torch.load(cached, map_location="cpu", weights_only=False)
        return blob["X"], blob.get("y"), list(blob["image_ids"])

    pts = sorted(cell_dir.glob("*.pt"))
    if not pts:
        raise FileNotFoundError(f"no .pt files in {cell_dir}")
    with ThreadPoolExecutor(max_workers=_LOAD_WORKERS) as pool:
        results = list(pool.map(_load_one_pt, pts))
    # Drop any (id, result) pairs where load failed.
    paired = [(p.stem, r) for p, r in zip(pts, results) if r is not None]
    n_dropped = len(pts) - len(paired)
    if n_dropped:
        print(f"  [loader] {cell_dir.name}: {n_dropped} of {len(pts)} files skipped")
    image_ids = [pid for pid, _ in paired]
    kept = [r for _, r in paired]
    X = torch.stack([a for a, _ in kept]).float()
    has_y = kept[0][1] is not None
    y = torch.tensor([yi for _, yi in kept], dtype=torch.long) if has_y else None

    if use_cache:
        tmp = cached.with_suffix(cached.suffix + f".tmp.{os.getpid()}")
        torch.save({"X": X, "y": y, "image_ids": image_ids}, tmp)
        tmp.replace(cached)  # atomic on POSIX
        print(f"  [loader] wrote {cached.name} ({X.shape}; {n_dropped} skipped)")
    return X, y, image_ids


def load_pool_dataset(
    dataset: str,
    *,
    cache_root: Path,
    split: str = "train",
    train_severities: Iterable[int] = (3,),
    corruptions: list[str] | None = None,
    include_clean: bool = True,
) -> PoolDataset:
    """Load pooled (clean + corrupted) (X, y) pairs from per-image cache.

    Args:
        cache_root: e.g. `data/post_hoc_adaptation`
        split: `train` (head fit) or `val` (hyperparam selection / early stop).
            Cache layout is `<cache_root>/<dataset>/<split>/<cell>/<id>.pt`.
        train_severities: severities to include in the corrupted pool (default sev=3).
        corruptions: corruption names to include. If None, includes all
            non-clean subdirs found under `<cache_root>/<dataset>/<split>/`.
        include_clean: whether to pool clean activations in.

    Joining strategy: load clean first to build `image_id → y` map; then for
    each corrupted cell, look up `y` by image_id. Skips ids missing from clean.
    """
    ds_root = Path(cache_root) / dataset / split
    if not ds_root.exists():
        raise FileNotFoundError(f"cache dir missing: {ds_root}")

    # Clean side first — needed for labels.
    clean_dir = ds_root / "clean"
    if not clean_dir.exists():
        raise FileNotFoundError(
            f"clean cache missing: {clean_dir} — run pair-gen --corruption clean first"
        )
    X_clean, y_clean, ids_clean = _load_cell_dir(clean_dir)
    assert y_clean is not None, "clean cache must include 'y' per image"
    y_by_id = dict(zip(ids_clean, y_clean.tolist()))

    X_chunks: list[torch.Tensor] = []
    y_chunks: list[torch.Tensor] = []
    source_chunks: list[list[str]] = []
    id_chunks: list[list[str]] = []

    if include_clean:
        X_chunks.append(X_clean)
        y_chunks.append(y_clean)
        source_chunks.append(["clean"] * X_clean.shape[0])
        id_chunks.append(ids_clean)

    # Corrupted cells.
    if corruptions is None:
        all_dirs = sorted(d for d in ds_root.iterdir() if d.is_dir() and d.name != "clean")
        # Filter to the requested severities.
        sev_suffixes = {f"_sev{s}" for s in train_severities}
        cell_dirs = [d for d in all_dirs if any(d.name.endswith(suf) for suf in sev_suffixes)]
    else:
        cell_dirs = []
        for c in corruptions:
            for s in train_severities:
                d = ds_root / f"{c}_sev{s}"
                if d.exists():
                    cell_dirs.append(d)

    for d in cell_dirs:
        X_c, _, ids_c = _load_cell_dir(d)
        # Filter to ids present in clean (drop any orphans).
        y_c_list, keep_idx, keep_ids = [], [], []
        for i, image_id in enumerate(ids_c):
            if image_id in y_by_id:
                y_c_list.append(y_by_id[image_id])
                keep_idx.append(i)
                keep_ids.append(image_id)
        if not keep_idx:
            continue
        X_chunks.append(X_c[keep_idx])
        y_chunks.append(torch.tensor(y_c_list, dtype=torch.long))
        source_chunks.append([d.name] * len(keep_idx))
        id_chunks.append(keep_ids)

    X = torch.cat(X_chunks, dim=0)
    y = torch.cat(y_chunks, dim=0)
    source = [s for chunk in source_chunks for s in chunk]
    ids = [s for chunk in id_chunks for s in chunk]
    return PoolDataset(X=X, y=y, source=source, image_ids=ids)


# =============================================================================
# Head retrain — two methods
# =============================================================================
def retrain_logistic_regression(
    X_scaled: np.ndarray,
    y: np.ndarray,
    *,
    num_classes: int,
    l2_reg: float = 1.0e-4,
    max_iter: int = 1000,
    seed: int = 42,
) -> LinearProbe:
    """Closed-form retrain via sklearn LogisticRegression.

    Returns a `LinearProbe` with the trained `linear.weight` (C, K) and
    `linear.bias` (C,) loaded from sklearn's `coef_` and `intercept_`.
    """
    from sklearn.linear_model import LogisticRegression
    K = X_scaled.shape[1]
    clf = LogisticRegression(
        C=1.0 / max(l2_reg, 1e-12),
        max_iter=max_iter,
        multi_class="auto",
        solver="lbfgs",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_scaled, y)
    head = LinearProbe(input_dim=K, num_classes=num_classes)
    # sklearn outputs (C-1) rows if binary; expand for safety (we have ≥10 classes here).
    coef = clf.coef_
    intercept = clf.intercept_
    if coef.shape[0] != num_classes:
        raise ValueError(
            f"unexpected coef shape {coef.shape}; want ({num_classes}, {K})"
        )
    with torch.no_grad():
        head.linear.weight.copy_(torch.from_numpy(coef).float())
        head.linear.bias.copy_(torch.from_numpy(intercept).float())
    return head


def retrain_short_sgd(
    X_scaled: torch.Tensor,
    y: torch.Tensor,
    *,
    num_classes: int,
    warm_init: LinearProbe | None = None,
    epochs: int = 10,
    lr: float = 1.0e-4,
    batch_size: int = 512,
    l2_reg: float = 1.0e-4,
    seed: int = 42,
    device: str = "cuda",
) -> LinearProbe:
    """Warm-start short SGD over the linear head.

    If `warm_init` is provided, copies its weights into the new head before
    training (preserves Phase-1 baseline). Otherwise trains from scratch.
    """
    torch.manual_seed(seed)
    K = X_scaled.shape[1]
    head = LinearProbe(input_dim=K, num_classes=num_classes).to(device)
    if warm_init is not None:
        head.load_state_dict(warm_init.state_dict())
    head.train()

    X = X_scaled.to(device).float()
    y = y.to(device).long()
    N = X.shape[0]

    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=l2_reg)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        total_loss = 0.0
        for start in range(0, N, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            logits = head(X[idx])
            loss = loss_fn(logits, y[idx])
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * idx.shape[0]
        avg = total_loss / N
        if ep == 0 or ep == epochs - 1 or (ep + 1) % 5 == 0:
            print(f"  [s3v1-sgd] epoch {ep + 1}/{epochs}  loss={avg:.4f}")

    head.eval().to("cpu")
    return head


# =============================================================================
# Top-level: train + save
# =============================================================================
def fit_pooled(
    dataset: str,
    *,
    artifacts: dict,
    cache_root: Path,
    out_dir: Path,
    train_severities: Iterable[int] = (3,),
    method: str = "logistic_regression",
    sgd_epochs: int = 10,
    sgd_lr: float = 1.0e-4,
    sgd_batch_size: int = 512,
    l2_reg: float = 1.0e-4,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    """Pool clean + corrupted activations → retrain head → save.

    Outputs (`out_dir`):
      head.pt        torch.save(head.state_dict())
      summary.json   training metadata + train/clean-train accuracy

    Returns the summary dict.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = load_pool_dataset(
        dataset,
        cache_root=cache_root,
        train_severities=tuple(train_severities),
        include_clean=True,
    )
    n_clean = sum(1 for s in pool.source if s == "clean")
    n_corrupt = len(pool.source) - n_clean
    print(f"[s3v1] {dataset}: pooled N={pool.X.shape[0]} "
          f"(clean={n_clean}, corrupt={n_corrupt}, sev={list(train_severities)})")

    # Apply the upstream scaler (StandardScaler — fitted on Phase-1 clean train).
    scaler = artifacts["scaler"]
    X_scaled = scaler.transform(pool.X.numpy())
    manifest = artifacts["manifest"]
    num_classes = int(manifest["num_classes"])

    if method == "logistic_regression":
        head = retrain_logistic_regression(
            X_scaled, pool.y.numpy(),
            num_classes=num_classes, l2_reg=l2_reg, seed=seed,
        )
    elif method == "short_sgd":
        head = retrain_short_sgd(
            torch.from_numpy(X_scaled).float(), pool.y,
            num_classes=num_classes,
            warm_init=artifacts["linear_head"].cpu(),
            epochs=sgd_epochs, lr=sgd_lr, batch_size=sgd_batch_size,
            l2_reg=l2_reg, seed=seed, device=device,
        )
    else:
        raise ValueError(f"unknown method: {method!r}")

    # Train-set accuracy (sanity).
    with torch.no_grad():
        Xt = torch.from_numpy(X_scaled).float()
        logits = head(Xt)
        train_acc = float((logits.argmax(-1) == pool.y).float().mean().item())

    # Clean-only accuracy on the training-set clean rows (no test contamination).
    clean_mask = torch.tensor([s == "clean" for s in pool.source], dtype=torch.bool)
    with torch.no_grad():
        Xc = Xt[clean_mask]
        yc = pool.y[clean_mask]
        clean_train_acc = float((head(Xc).argmax(-1) == yc).float().mean().item())

    torch.save(head.state_dict(), out_dir / "head.pt")
    summary = {
        "dataset": dataset,
        "method": method,
        "train_severities": list(train_severities),
        "n_pool": int(pool.X.shape[0]),
        "n_clean": n_clean,
        "n_corrupt": n_corrupt,
        "num_classes": num_classes,
        "K": int(pool.X.shape[1]),
        "l2_reg": l2_reg,
        "seed": seed,
        "train_acc_pooled": train_acc,
        "clean_train_acc": clean_train_acc,
        "method_kwargs": (
            {"epochs": sgd_epochs, "lr": sgd_lr, "batch_size": sgd_batch_size}
            if method == "short_sgd" else {"max_iter": 1000}
        ),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[s3v1] {dataset}: train_acc_pooled={train_acc:.3f}  "
          f"clean_train_acc={clean_train_acc:.3f}")
    print(f"[s3v1] saved → {out_dir}")
    return summary

"""Phase 5 S3-V2 — corruption-specific per-family heads + family detector.

Two artefacts:
  (a) **10 per-family heads** `W_V2^f` — each retrained on
      `D_clean ∪ ⋃_s D_corrupt^{(f, s)}` (clean + that family at all training
      severities pooled). Reuses `retrain.pooled.fit_pooled` machinery internally.
  (b) **Family detector** MLP `g: R^K → R^{10}` — classifies which corruption
      family produced an activation. Input is concept activation (post-softmax,
      K-dim) — same channel S3-V2 routes on at inference. Trained on
      `⋃_{f,s} D_corrupt^{(f,s)}` with family labels; clean activations excluded
      (the detector is only invoked when corruption is suspected; alternative
      is "no-corruption-detected" → clean head, but that's a separate decision).

Test-time routing:
  - **Oracle** (`known f` from ground-truth corruption tag): upper bound; reports
    "head per family was the right call IF the family is known". Lower bound on
    practical performance.
  - **Detected** (`g(a)` argmax): realistic; head selection accuracy depends on
    detector quality.

Both reported in the eval-grid output.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch
from torch import nn

from recovery.retrain.pooled import (
    _load_cell_dir,
    fit_pooled,
)


# =============================================================================
# Family detector MLP
# =============================================================================
class FamilyDetector(nn.Module):
    """MLP from K-dim concept activation to corruption-family logits."""

    def __init__(self, input_dim: int, n_families: int, hidden_dim: int = 256,
                 n_layers: int = 2):
        super().__init__()
        layers = []
        in_d = input_dim
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(in_d, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            in_d = hidden_dim
        layers.append(nn.Linear(in_d, n_families))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_family_detector_dataset(
    dataset: str,
    *,
    cache_root: Path,
    corruptions: list[str],
    severities: Iterable[int],
    split: str = "train",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load (X, family_idx) pairs for family-detector training.

    Iterates `<cache_root>/<dataset>/<split>/<corruption>_sev<s>/*.pt` for each
    (corruption, severity) in (corruptions × severities). family_idx is the
    index of the corruption in the input `corruptions` list (canonical order).

    `split` is `train` (head fit) or `val` (hyperparam selection / early stop).

    Returns:
      X: (N, K) — pooled concept activations
      y: (N,)   — corruption-family index ∈ [0, len(corruptions))
    """
    ds_root = Path(cache_root) / dataset / split
    chunks_X, chunks_y = [], []
    for f_idx, corruption in enumerate(corruptions):
        for sev in severities:
            cell = ds_root / f"{corruption}_sev{sev}"
            if not cell.exists():
                continue
            X_c, _, _ = _load_cell_dir(cell)
            chunks_X.append(X_c)
            chunks_y.append(torch.full((X_c.shape[0],), f_idx, dtype=torch.long))
    if not chunks_X:
        raise FileNotFoundError(
            f"no corrupted cells found under {ds_root} for "
            f"corruptions={corruptions} severities={list(severities)}"
        )
    return torch.cat(chunks_X, dim=0), torch.cat(chunks_y, dim=0)


def train_family_detector(
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    n_families: int,
    hidden_dim: int = 256,
    n_layers: int = 2,
    epochs: int = 20,
    lr: float = 1.0e-3,
    batch_size: int = 512,
    l2_reg: float = 1.0e-4,
    seed: int = 42,
    val_frac: float = 0.1,
    device: str = "cuda",
) -> tuple[FamilyDetector, dict]:
    """Train family detector with a small held-out val split."""
    torch.manual_seed(seed)
    K = X.shape[1]
    detector = FamilyDetector(input_dim=K, n_families=n_families,
                              hidden_dim=hidden_dim, n_layers=n_layers).to(device)

    # Shuffle + split.
    N = X.shape[0]
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(seed))
    X = X[perm].to(device).float()
    y = y[perm].to(device).long()
    n_val = int(N * val_frac)
    X_val, y_val = X[:n_val], y[:n_val]
    X_tr, y_tr = X[n_val:], y[n_val:]
    print(f"  [s3v2-det] N={N} train={X_tr.shape[0]} val={X_val.shape[0]} "
          f"families={n_families}")

    opt = torch.optim.Adam(detector.parameters(), lr=lr, weight_decay=l2_reg)
    loss_fn = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    history: list[dict] = []
    for ep in range(epochs):
        detector.train()
        perm = torch.randperm(X_tr.shape[0], device=device)
        total_loss = 0.0
        for start in range(0, X_tr.shape[0], batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            logits = detector(X_tr[idx])
            loss = loss_fn(logits, y_tr[idx])
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * idx.shape[0]
        train_loss = total_loss / X_tr.shape[0]

        detector.eval()
        with torch.no_grad():
            val_acc = float((detector(X_val).argmax(-1) == y_val).float().mean().item())
            train_acc = float((detector(X_tr).argmax(-1) == y_tr).float().mean().item())
        best_val_acc = max(best_val_acc, val_acc)
        history.append({"epoch": ep + 1, "train_loss": train_loss,
                        "train_acc": train_acc, "val_acc": val_acc})
        if ep == 0 or ep == epochs - 1 or (ep + 1) % 5 == 0:
            print(f"  [s3v2-det] ep {ep + 1}/{epochs}  loss={train_loss:.4f}  "
                  f"train_acc={train_acc:.3f}  val_acc={val_acc:.3f}")

    detector.eval().to("cpu")
    summary = {
        "n_train": int(X_tr.shape[0]),
        "n_val": int(X_val.shape[0]),
        "n_families": n_families,
        "hidden_dim": hidden_dim,
        "n_layers": n_layers,
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "l2_reg": l2_reg,
        "best_val_acc": best_val_acc,
        "final_train_acc": history[-1]["train_acc"],
        "final_val_acc": history[-1]["val_acc"],
        "history": history,
    }
    return detector, summary


# =============================================================================
# Per-family heads — reuse fit_pooled with corruptions filter
# =============================================================================
def train_per_family_heads(
    dataset: str,
    *,
    artifacts: dict,
    cache_root: Path,
    out_dir: Path,
    corruptions: list[str],
    severities: Iterable[int],
    method: str = "logistic_regression",
    l2_reg: float = 1.0e-4,
    sgd_epochs: int = 10,
    sgd_lr: float = 1.0e-4,
    sgd_batch_size: int = 512,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    """Train 10 per-family heads (one per corruption).

    Each head reuses `fit_pooled` infrastructure with `corruptions=[f]` so the
    pool is `clean ∪ {family-f}`. Saves to `<out_dir>/heads/<family>.pt`.
    """
    out_dir = Path(out_dir)
    heads_dir = out_dir / "heads"
    heads_dir.mkdir(parents=True, exist_ok=True)
    per_family: dict[str, dict] = {}
    for corruption in corruptions:
        family_out = heads_dir / corruption
        family_out.mkdir(parents=True, exist_ok=True)
        # fit_pooled reads (clean + matching corrupted-cells); supply just this
        # one corruption to restrict the pool.
        # We monkey-patch via a custom call signature by setting corruptions=[corruption]
        # in load_pool_dataset — but fit_pooled doesn't expose corruptions=, so
        # we replicate its body minimally with the filtered loader below.
        from recovery.retrain.pooled import (
            load_pool_dataset, retrain_logistic_regression, retrain_short_sgd,
        )
        pool = load_pool_dataset(
            dataset, cache_root=cache_root,
            train_severities=tuple(severities),
            corruptions=[corruption],
            include_clean=True,
        )
        scaler = artifacts["scaler"]
        X_scaled = scaler.transform(pool.X.numpy())
        num_classes = int(artifacts["manifest"]["num_classes"])
        if method == "logistic_regression":
            head = retrain_logistic_regression(
                X_scaled, pool.y.numpy(),
                num_classes=num_classes, l2_reg=l2_reg, seed=seed,
            )
        else:
            import numpy as np
            head = retrain_short_sgd(
                torch.from_numpy(np.asarray(X_scaled)).float(), pool.y,
                num_classes=num_classes,
                warm_init=artifacts["linear_head"].cpu(),
                epochs=sgd_epochs, lr=sgd_lr, batch_size=sgd_batch_size,
                l2_reg=l2_reg, seed=seed, device=device,
            )
        with torch.no_grad():
            Xt = torch.from_numpy(X_scaled).float()
            train_acc = float((head(Xt).argmax(-1) == pool.y).float().mean().item())
        torch.save(head.state_dict(), family_out / "head.pt")
        per_family[corruption] = {
            "n_pool": int(pool.X.shape[0]),
            "train_acc": train_acc,
        }
        print(f"  [s3v2-head] {corruption}: N={pool.X.shape[0]}  train_acc={train_acc:.3f}")
    return per_family


# =============================================================================
# Top-level
# =============================================================================
def fit_per_family(
    dataset: str,
    *,
    artifacts: dict,
    cache_root: Path,
    out_dir: Path,
    corruptions: list[str],
    severities: Iterable[int],
    method: str = "logistic_regression",
    detector_cfg: dict | None = None,
    l2_reg: float = 1.0e-4,
    sgd_epochs: int = 10,
    sgd_lr: float = 1.0e-4,
    sgd_batch_size: int = 512,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    """Train 10 per-family heads + family-detector MLP. Save to `<out_dir>/`.

    Output layout:
      <out_dir>/heads/<corruption>/head.pt    # 10 files
      <out_dir>/detector.pt                   # MLP state_dict
      <out_dir>/summary.json                  # all metadata
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detector_cfg = detector_cfg or {}
    print(f"[s3v2] {dataset}: training 10 per-family heads + detector")

    per_family = train_per_family_heads(
        dataset, artifacts=artifacts, cache_root=cache_root, out_dir=out_dir,
        corruptions=corruptions, severities=severities,
        method=method, l2_reg=l2_reg,
        sgd_epochs=sgd_epochs, sgd_lr=sgd_lr, sgd_batch_size=sgd_batch_size,
        seed=seed, device=device,
    )

    print(f"[s3v2] training family detector …")
    X_det, y_det = load_family_detector_dataset(
        dataset, cache_root=cache_root,
        corruptions=corruptions, severities=severities,
    )
    # Scale detector input through the same StandardScaler used by the
    # per-family heads — raw post-softmax K-dim activations (~1/K per entry)
    # are too small for the MLP to escape uniform-output equilibrium.
    import numpy as np
    X_det = torch.from_numpy(
        artifacts["scaler"].transform(X_det.numpy()).astype(np.float32)
    )
    detector, det_summary = train_family_detector(
        X_det, y_det,
        n_families=len(corruptions),
        hidden_dim=int(detector_cfg.get("hidden_dim", 256)),
        n_layers=int(detector_cfg.get("n_layers", 2)),
        epochs=int(detector_cfg.get("epochs", 20)),
        lr=float(detector_cfg.get("lr", 1.0e-3)),
        batch_size=int(detector_cfg.get("batch_size", 512)),
        l2_reg=float(detector_cfg.get("l2_reg", 1.0e-4)),
        seed=seed, device=device,
    )
    torch.save(detector.state_dict(), out_dir / "detector.pt")

    summary = {
        "dataset": dataset,
        "corruptions": list(corruptions),
        "severities": list(severities),
        "method": method,
        "per_family": per_family,
        "detector": det_summary,
        "num_classes": int(artifacts["manifest"]["num_classes"]),
        "K": int(artifacts["manifest"]["n_clusters"]),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[s3v2] saved → {out_dir}")
    return summary


# =============================================================================
# Test-time routing helpers
# =============================================================================
def route_oracle(family_name: str, heads: dict[str, nn.Module]) -> nn.Module:
    """Pick the head for the known corruption family (oracle routing)."""
    return heads[family_name]


def route_detected(
    a: torch.Tensor,
    detector: FamilyDetector,
    heads: dict[str, nn.Module],
    corruptions: list[str],
) -> nn.Module:
    """Pick the head whose family-detector logit is argmax (realistic routing).

    `a` is the (single-image OR batch) K-dim concept activation. For a batch,
    the caller is responsible for handling mixed routing per row (loop or
    bincount + per-head forward).
    """
    with torch.no_grad():
        if a.ndim == 1:
            a = a.unsqueeze(0)
        idx = int(detector(a).argmax(-1).item())
    return heads[corruptions[idx]]

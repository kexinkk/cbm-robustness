"""S2-V1 — single closed-form recovery layer.

Solves the ridge-regularized linear regression `W_r = argmin ||A_corrupt W - A_clean||² + λ||W||²`
over all (corruption, severity) cells in the train pair-cache. Pairs are joined
on image_id across `<root>/<ds>/<split>/clean/<id>.pt` and
`<root>/<ds>/<split>/<corruption>_sev<s>/<id>.pt`.

At inference, recovered = `a_corrupt @ W_r` (row-vector convention; W_r is K×K).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch

from recovery.retrain.pooled import _load_cell_dir
from recovery.ridge import DEFAULT_L2_REL, solve_ridge

#: CR ridge solvers.
#:   "absolute_f32" (LEGACY default, bit-identical to the pre-2026-09-29 code):
#:       float32 accumulate + float32 `solve(XtX + l2_reg*I, XtY)`. On DCBM's
#:       post-softmax activations this system has cond ~1e12 and float32 carries
#:       no significant digits (see `ridge.py` docstring).
#:   "relative_f64": float64 accumulate + `ridge.solve_ridge` (float64 solve,
#:       lambda = l2_rel * trace(XtX)/K) -- the cross-family harness's fix.
#:       REJECTED for Ch07 (2026-09-29): CR sits post-softmax PRE-scaler, so the
#:       isotropic trace-scaled lambda over-shrinks low-variance dims that the
#:       StandardScaler re-amplifies (CIFAR CR -9.7 pp vs b0).
#:   "absolute_f64": float64 accumulate + float64 `solve(XtX + l2_reg*I, XtY)`
#:       -- the legacy objective (same absolute lambda) with the precision fixed.
SOLVERS = ("absolute_f32", "relative_f64", "absolute_f64")


def _solve_f64(XtX64, XtY64, K, solver, l2_rel, l2_reg):
    """float64 solve for the two f64 solvers; returns (W64, ridge report)."""
    if solver == "relative_f64":
        W64 = solve_ridge(XtX64, XtY64, K, l2_rel)
        return W64, _ridge_report(XtX64, K, l2_rel, l2_reg)
    A = XtX64 + float(l2_reg) * torch.eye(K, device=XtX64.device, dtype=torch.float64)
    W64 = torch.linalg.solve(A, XtY64)
    ev = torch.linalg.eigvalsh(A)
    rep = {"l2_reg": float(l2_reg), "lambda": float(l2_reg),
           "trace_over_K": float(torch.diagonal(XtX64).sum() / K),
           "cond": float(ev.max() / ev.min()),
           "eig_max": float(ev.max()), "eig_min": float(ev.min()),
           "solve_dtype": "float64", "accumulate_dtype": "float64"}
    return W64, rep


def _check_solver(solver: str) -> None:
    if solver not in SOLVERS:
        raise ValueError(f"unknown CR solver {solver!r}; expected one of {SOLVERS}")


def _ridge_report(XtX64: torch.Tensor, K: int, l2_rel: float, l2_abs_legacy: float) -> dict:
    """float64 conditioning report: regularized (new) system + the legacy absolute one."""
    A = XtX64.double()
    eye = torch.eye(K, device=A.device, dtype=A.dtype)
    tr_K = float(torch.diagonal(A).sum() / K)
    lam = float(l2_rel) * tr_K
    ev = torch.linalg.eigvalsh(A + lam * eye)
    ev_old = torch.linalg.eigvalsh(A + float(l2_abs_legacy) * eye)
    return {
        "l2_rel": float(l2_rel), "lambda": lam, "trace_over_K": tr_K,
        "cond": float(ev.max() / ev.min()),
        "eig_max": float(ev.max()), "eig_min": float(ev.min()),
        "cond_legacy_absolute": float(ev_old.max() / ev_old.min()),
        "legacy_l2_abs": float(l2_abs_legacy),
        "solve_dtype": "float64", "accumulate_dtype": "float64",
    }


def _iter_cell_pairs(
    dataset: str, *, cache_root: Path, split: str,
    corruptions: list[str] | None, severities: Iterable[int],
):
    """Yield (A_corrupt, A_clean, source_tag) one cell at a time.

    Streams cells to avoid holding all ~1.5M imagenet pairs in RAM at once
    (~50 GB float32). Clean cache loaded once and indexed by id for O(1) lookup.
    """
    ds_root = Path(cache_root) / dataset / split
    clean_dir = ds_root / "clean"
    if not clean_dir.exists():
        raise FileNotFoundError(f"clean cache missing: {clean_dir}")

    X_clean, _, ids_clean = _load_cell_dir(clean_dir)
    clean_by_id = {pid: i for i, pid in enumerate(ids_clean)}

    if corruptions is None:
        all_dirs = sorted(d for d in ds_root.iterdir() if d.is_dir() and d.name != "clean")
        sev_suffixes = {f"_sev{s}" for s in severities}
        cell_dirs = [d for d in all_dirs if any(d.name.endswith(suf) for suf in sev_suffixes)]
    else:
        cell_dirs = [d for c in corruptions for s in severities
                     if (d := ds_root / f"{c}_sev{s}").exists()]

    for d in cell_dirs:
        X_c, _, ids_c = _load_cell_dir(d)
        keep_corr_idx, keep_clean_idx = [], []
        for i, pid in enumerate(ids_c):
            j = clean_by_id.get(pid)
            if j is not None:
                keep_corr_idx.append(i)
                keep_clean_idx.append(j)
        if not keep_corr_idx:
            print(f"  [recovery] {d.name}: no id overlap with clean, skip")
            continue
        kc = torch.tensor(keep_corr_idx, dtype=torch.long)
        kk = torch.tensor(keep_clean_idx, dtype=torch.long)
        A_corr = X_c[kc].contiguous().float()
        A_cln = X_clean[kk].contiguous().float()
        print(f"  [recovery] {d.name}: N={len(keep_corr_idx)} pairs")
        yield A_corr, A_cln, d.name
        # Free per-cell memory before next iteration.
        del X_c, A_corr, A_cln


def load_pairs_pooled(
    dataset: str, *,
    cache_root: Path,
    split: str = "train",
    corruptions: list[str] | None = None,
    severities: Iterable[int] = (3,),
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Backwards-compatible eager loader. Use for per-family (one cell each)
    or small datasets — pooled imagenet (1.5M pairs × K=2048 ≈ 12 GB each) OOMs."""
    A_corr_chunks, A_cln_chunks, src_chunks = [], [], []
    for A_corr, A_cln, name in _iter_cell_pairs(
        dataset, cache_root=cache_root, split=split,
        corruptions=corruptions, severities=severities,
    ):
        A_corr_chunks.append(A_corr)
        A_cln_chunks.append(A_cln)
        src_chunks.extend([name] * A_corr.shape[0])
    return torch.cat(A_corr_chunks, dim=0), torch.cat(A_cln_chunks, dim=0), src_chunks


def fit_recovery_single_streaming(
    dataset: str, *,
    cache_root: Path,
    split: str = "train",
    corruptions: list[str] | None = None,
    severities: Iterable[int] = (3,),
    l2_reg: float = 1.0e-4,
    device: str = "cuda",
    solver: str = "absolute_f32",
    l2_rel: float = DEFAULT_L2_REL,
) -> tuple[torch.Tensor, dict]:
    """Streaming ridge solve — accumulates XtX, XtY one cell at a time.

    Memory cost: O(K²) on device + one cell's pairs on CPU. Avoids the
    ~50 GB peak of materializing all 1.5M imagenet pairs at once.

    `solver` selects the ridge (see `SOLVERS`); the legacy default keeps the
    absolute-l2 float32 path bit-identical. `l2_rel` is used only by
    "relative_f64", `l2_reg` only by "absolute_f32".
    """
    _check_solver(solver)
    if solver in ("relative_f64", "absolute_f64"):
        return _fit_streaming_relative_f64(
            dataset, cache_root=cache_root, split=split, corruptions=corruptions,
            severities=severities, l2_rel=l2_rel, l2_reg_legacy=l2_reg, device=device,
            solver=solver,
        )
    XtX = None
    XtY = None
    YtY_diag = 0.0  # ||Y||² accumulator for residual reporting
    YminusX_sq = 0.0  # ||Y - X||² accumulator (identity-map baseline)
    K = None
    N = 0
    sources_seen: list[str] = []

    for A_corr_cpu, A_cln_cpu, name in _iter_cell_pairs(
        dataset, cache_root=cache_root, split=split,
        corruptions=corruptions, severities=severities,
    ):
        X = A_corr_cpu.to(device)
        Y = A_cln_cpu.to(device)
        if K is None:
            K = X.shape[1]
            XtX = torch.zeros(K, K, device=device)
            XtY = torch.zeros(K, K, device=device)
        XtX += X.T @ X
        XtY += X.T @ Y
        YtY_diag += float((Y * Y).sum().item())
        YminusX_sq += float(((Y - X) ** 2).sum().item())
        N += X.shape[0]
        sources_seen.append(name)
        del X, Y

    if XtX is None:
        raise RuntimeError("no pairs loaded — check cache_root + corruptions/severities")

    XtX_reg = XtX + l2_reg * torch.eye(K, device=device)
    W_r = torch.linalg.solve(XtX_reg, XtY)

    # Residual via the accumulators: ||Y - X W||² = ||Y||² - 2 tr(Y^T X W) + tr(W^T X^T X W)
    # = YtY - 2 tr(XtY^T W) + tr(W^T XtX W)
    with torch.no_grad():
        trace1 = float((XtY * W_r).sum().item())  # tr(XtY^T W) = sum(XtY ⊙ W)
        trace2 = float((W_r * (XtX @ W_r)).sum().item())
        residual_sq = YtY_diag - 2 * trace1 + trace2
        residual = (residual_sq ** 0.5) / (YtY_diag ** 0.5) if YtY_diag > 0 else float("nan")
        baseline = (YminusX_sq ** 0.5) / (YtY_diag ** 0.5) if YtY_diag > 0 else float("nan")
    summary = {
        "n_pairs": int(N),
        "K": int(K),
        "l2_reg": float(l2_reg),
        "rel_residual_recovery": float(residual),
        "rel_residual_identity": float(baseline),
        "frobenius_W_r_minus_I": float((W_r - torch.eye(K, device=device)).norm().item()),
        "n_cells_pooled": len(sources_seen),
        "solver": "absolute_f32",
    }
    return W_r.cpu(), summary


def _fit_streaming_relative_f64(
    dataset: str, *, cache_root: Path, split: str, corruptions, severities,
    l2_rel: float, l2_reg_legacy: float, device: str, solver: str = "relative_f64",
) -> tuple[torch.Tensor, dict]:
    """Streaming CR with float64 accumulation + float64 solve (relative or absolute lambda)."""
    XtX = XtY = None
    YtY = 0.0
    YminusX_sq = 0.0
    K = None
    N = 0
    sources_seen: list[str] = []
    for A_corr_cpu, A_cln_cpu, name in _iter_cell_pairs(
        dataset, cache_root=cache_root, split=split,
        corruptions=corruptions, severities=severities,
    ):
        X = A_corr_cpu.to(device).double()
        Y = A_cln_cpu.to(device).double()
        if K is None:
            K = X.shape[1]
            XtX = torch.zeros(K, K, device=device, dtype=torch.float64)
            XtY = torch.zeros(K, K, device=device, dtype=torch.float64)
        XtX += X.T @ X
        XtY += X.T @ Y
        YtY += float((Y * Y).sum().item())
        YminusX_sq += float(((Y - X) ** 2).sum().item())
        N += X.shape[0]
        sources_seen.append(name)
        del X, Y
    if XtX is None:
        raise RuntimeError("no pairs loaded — check cache_root + corruptions/severities")

    W64, rep = _solve_f64(XtX, XtY, K, solver, l2_rel, l2_reg_legacy)  # float64
    with torch.no_grad():
        trace1 = float((XtY * W64).sum().item())
        trace2 = float((W64 * (XtX @ W64)).sum().item())
        residual_sq = max(YtY - 2 * trace1 + trace2, 0.0)
        residual = (residual_sq ** 0.5) / (YtY ** 0.5) if YtY > 0 else float("nan")
        baseline = (YminusX_sq ** 0.5) / (YtY ** 0.5) if YtY > 0 else float("nan")
    W_r = W64.float()
    summary = {
        "n_pairs": int(N),
        "K": int(K),
        "rel_residual_recovery": float(residual),
        "rel_residual_identity": float(baseline),
        "frobenius_W_r_minus_I": float((W64 - torch.eye(K, device=device, dtype=W64.dtype)).norm().item()),
        "n_cells_pooled": len(sources_seen),
        "solver": solver,
        "ridge": rep,
    }
    return W_r.cpu(), summary


def fit_recovery_single(
    A_corrupt: torch.Tensor,
    A_clean: torch.Tensor,
    *,
    l2_reg: float = 1.0e-4,
    device: str = "cuda",
    solver: str = "absolute_f32",
    l2_rel: float = DEFAULT_L2_REL,
) -> tuple[torch.Tensor, dict]:
    """Closed-form ridge `W_r = (X^T X + λI)^{-1} X^T Y` where X=A_corrupt, Y=A_clean.

    Eager API — for small/per-family use. For pooled imagenet, use
    `fit_recovery_single_streaming` to avoid OOM on ~50 GB peak RAM.

    `solver` selects the ridge (see `SOLVERS`); the legacy default keeps the
    absolute-l2 float32 path bit-identical.
    """
    _check_solver(solver)
    if solver in ("relative_f64", "absolute_f64"):
        X = A_corrupt.to(device).double()
        Y = A_clean.to(device).double()
        N, K = X.shape
        XtX = X.T @ X
        XtY = X.T @ Y
        W64, rep = _solve_f64(XtX, XtY, K, solver, l2_rel, l2_reg)
        with torch.no_grad():
            residual = (Y - X @ W64).norm() / Y.norm()
            baseline = (Y - X).norm() / Y.norm()
        summary = {
            "n_pairs": int(N),
            "K": int(K),
            "rel_residual_recovery": float(residual.item()),
            "rel_residual_identity": float(baseline.item()),
            "frobenius_W_r_minus_I": float((W64 - torch.eye(K, device=device, dtype=W64.dtype)).norm().item()),
            "solver": solver,
            "ridge": rep,
        }
        return W64.float().cpu(), summary

    X = A_corrupt.to(device).float()
    Y = A_clean.to(device).float()
    N, K = X.shape
    XtX = X.T @ X + l2_reg * torch.eye(K, device=device)
    XtY = X.T @ Y
    W_r = torch.linalg.solve(XtX, XtY)

    with torch.no_grad():
        Y_pred = X @ W_r
        residual = (Y - Y_pred).norm() / Y.norm()
        baseline = (Y - X).norm() / Y.norm()
    summary = {
        "n_pairs": int(N),
        "K": int(K),
        "l2_reg": float(l2_reg),
        "rel_residual_recovery": float(residual.item()),
        "rel_residual_identity": float(baseline.item()),
        "frobenius_W_r_minus_I": float((W_r - torch.eye(K, device=device)).norm().item()),
        "solver": "absolute_f32",
    }
    return W_r.cpu(), summary


def apply_recovery(
    a: torch.Tensor, W_r: torch.Tensor,
) -> torch.Tensor:
    """Inference-side: recovered concept activations = `a @ W_r` (row-vector convention)."""
    return a @ W_r.to(a.device, a.dtype)

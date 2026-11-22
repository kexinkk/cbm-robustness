"""Shared glue for the tta_conda_robust study (ImageNet, arm-2 robust-512).

Owns: config load, canonical class order, robust-subset selection, clean-train
activation loading, and per-CBM reduced-bank construction (top-512 lowest-d_k +
native-method head refit) written in each CBM's OWN native artifact schema so all
downstream loading reuses the existing loaders + `CondaShim.from_*`.

Canonical class order = sorted ImageNet wnids (what `lfcbm.core.load_emb_split`
returns for every CBM, since the CLIP-ViT-B/16 embeddings are shared). CLIP-ZS
class names come from `imagenet_classes.txt`, which is in that same order.
"""
from __future__ import annotations

import json
import pickle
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

from recovery.conda.shim import CondaShim  # noqa: E402
from common.seeding import set_all_seeds  # noqa: E402


# =============================================================================
# Config + paths
# =============================================================================
def load_cfg() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text())


def base_dir(cbm: str, arm: str, seed: int) -> Path:
    return HERE / "base" / cbm / arm / f"seed{seed}"


def source_stats_path(cbm: str, arm: str, seed: int) -> Path:
    return HERE / "source_stats" / cbm / arm / f"seed{seed}.pt"


def adapt_dir(cbm: str, arm: str, method: str, corruption: str, severity: int, seed: int,
              tag: str | None = None) -> Path:
    root = HERE / ("adapt" if not tag else f"adapt_{tag}")
    return root / cbm / arm / method / f"{corruption}_sev{severity}" / f"seed{seed}"


def grid_path(cbm: str, arm: str, method: str, seed: int) -> Path:
    return HERE / "grid" / cbm / arm / method / f"seed{seed}.jsonl"


# =============================================================================
# Canonical class order + CLIP-ZS names
# =============================================================================
def clean_split(dataset: str, split: str):
    """(ids, X[N,512] float32, y[N] int64, classes[list]) in canonical order."""
    from cbm.lfcbm.core import load_emb_split
    return load_emb_split(dataset, split)


def clip_zs_class_names(dataset: str, classes: list[str]) -> list[str]:
    """Human-readable class names aligned to the canonical `classes` order."""
    from references.zs_text import class_names_for
    names = class_names_for(dataset)
    if len(names) != len(classes):
        raise ValueError(
            f"class-name count {len(names)} != canonical classes {len(classes)}; "
            f"CLIP-ZS prompt alignment would be wrong"
        )
    return names


# =============================================================================
# Robust-subset selection (top-512 lowest d_k, in-sample)
# =============================================================================
def robust_keep_idx(cbm_cfg: dict, arm_cfg: dict) -> np.ndarray:
    """Concept indices (into the full bank) for the robust subset — the `size`
    concepts with the smallest `rank_by` value. Returned sorted ascending so the
    reduced bank keeps a stable, original-order column layout."""
    sub = arm_cfg["subset"]
    df = pd.read_csv(REPO_ROOT / cbm_cfg["dk_table"])
    col = sub["rank_by"]
    if col not in df.columns:
        raise ValueError(f"rank_by={col!r} not in {list(df.columns)}")
    asc = sub.get("order", "ascending") == "ascending"
    ranked = df.sort_values(col, ascending=asc)["concept_id"].to_numpy().astype(int)
    keep = ranked[: int(sub["size"])]
    return np.sort(keep)


# =============================================================================
# Full-bank artifact loading + shim (arm-1 reference / LPA)
# =============================================================================
def load_full_artifacts(cbm: str, cbm_cfg: dict, device: str = "cpu") -> dict:
    if cbm_cfg["kind"] == "dcbm":
        from cbm.dcbm.persistence import load_cbm_artifacts
        from datasets.paths import CHECKPOINT_DIR
        return load_cbm_artifacts(CHECKPOINT_DIR / cbm_cfg["bank_ckpt"], device=device)
    if cbm_cfg["kind"] == "lfcbm":
        from cbm.lfcbm import core as lf
        return lf.load_artifacts(REPO_ROOT / cbm_cfg["model"], device=device)
    if cbm_cfg["kind"] == "pcbm":
        from cbm.pcbm import core as pc
        return pc.load_artifacts(REPO_ROOT / cbm_cfg["model"], device=device)
    raise ValueError(f"unknown kind {cbm_cfg['kind']!r}")


def shim_from_artifacts(kind: str, art: dict, device: str = "cpu") -> CondaShim:
    return {
        "dcbm": CondaShim.from_dcbm,
        "lfcbm": CondaShim.from_lfcbm,
        "pcbm": CondaShim.from_pcbm,
    }[kind](art, device=device)


# =============================================================================
# Reduced-bank build — writes native-schema artifacts under base_dir()
# =============================================================================
def build_reduced(cbm: str, cbm_cfg: dict, arm_cfg: dict, seed: int, *,
                  dataset: str, device: str = "cuda") -> Path:
    """Build the robust-512 reduced bank + native-method refit head for one
    (cbm, seed). Writes a native-schema model dir loadable by `load_reduced`."""
    set_all_seeds(seed)
    out = base_dir(cbm, "robust512", seed)
    out.mkdir(parents=True, exist_ok=True)
    keep = robust_keep_idx(cbm_cfg, arm_cfg)
    (out / "keep_idx.json").write_text(json.dumps({"keep_idx": keep.tolist(),
                                                   "size": int(keep.size),
                                                   "rank_by": arm_cfg["subset"]["rank_by"]}))
    kind = cbm_cfg["kind"]
    if kind == "dcbm":
        _build_reduced_dcbm(cbm_cfg, keep, seed, out, dataset, device)
    elif kind == "lfcbm":
        _build_reduced_glmsaga("lfcbm", cbm_cfg, keep, seed, out, dataset, device)
    elif kind == "pcbm":
        _build_reduced_glmsaga("pcbm", cbm_cfg, keep, seed, out, dataset, device)
    else:
        raise ValueError(kind)
    return out


def _standardize_fit(x: torch.Tensor):
    mean = x.mean(0)
    std = x.std(0).clamp_min(1e-8)
    return mean, std


def _build_reduced_dcbm(cbm_cfg, keep, seed, out: Path, dataset, device):
    """DCBM reduced: softmax over reduced centroids → refit StandardScaler +
    L1 linear head (native Adam + val-loss early stopping, mirroring the deployed
    `cached_fit.fit_head_cached`). Saves persistence schema."""
    from sklearn.preprocessing import StandardScaler
    art = load_full_artifacts("dcbm", cbm_cfg, device=device)
    C = art["centroids"].to(device).float()[keep]            # (512, D)
    inv = 1.0 / (C ** 2).sum(1)                               # (512,)
    _, Xtr, ytr, classes = clean_split(dataset, "train")
    _, Xva, yva, _ = clean_split(dataset, "val")
    rc = load_cfg()["refit"]["dcbm"]

    def reduced_acts(X):
        outs = []
        with torch.no_grad():
            for i in range(0, len(X), 100_000):
                raw = (X[i:i+100_000].to(device).float() @ C.t()) * inv
                outs.append(torch.softmax(raw, dim=1).cpu())
        return torch.cat(outs)

    acts_tr = reduced_acts(Xtr)
    acts_va = reduced_acts(Xva)
    scaler = StandardScaler().fit(acts_tr.numpy())
    Xstd = torch.from_numpy(scaler.transform(acts_tr.numpy())).float()
    Xva_std = torch.from_numpy(scaler.transform(acts_va.numpy())).float()
    W, b, meta = _fit_logistic_l1(Xstd, ytr, Xva_std, yva, len(classes), rc, device, seed=seed)

    torch.save(C.cpu(), out / "centroids.pt")
    with open(out / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    torch.save({"linear.weight": W.cpu(), "linear.bias": b.cpu()}, out / "linear_head.pt")
    (out / "manifest.json").write_text(json.dumps(
        {"kind": "dcbm", "K": int(keep.size), "seed": seed, "refit": rc, **meta}, indent=2))


def _fit_logistic_l1(X, y, Xva, yva, n_classes, rc, device, *, seed=0, log_every=50):
    """Native DCBM head: linear + Adam + L1(lambda_1), CE loss, best-val-loss
    early stopping. Optimizer/selection mirror the deployed head
    (`cached_fit.fit_head_cached`): the earlier SGD-lr=1e-4 refit never converged
    (clean val ~0.47 vs deployed 0.72)."""
    from common.seeding import set_all_seeds
    set_all_seeds(seed)                                        # LinearProbe init parity
    X, y = X.to(device), y.to(device)
    Xva, yva = Xva.to(device), yva.to(device)
    lin = torch.nn.Linear(X.shape[1], n_classes).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=float(rc["lr"]))
    bs, lam = int(rc["batch_size"]), float(rc["lambda_1"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best = {"val_loss": float("inf"), "state": None, "epoch": 0, "val_acc": 0.0}
    for ep in range(int(rc["epochs"])):
        lin.train()
        perm = torch.randperm(len(X), generator=gen).to(device)
        for i in range(0, len(X), bs):
            idx = perm[i:i+bs]
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(lin(X[idx]), y[idx]) \
                + lam * lin.weight.abs().sum()
            loss.backward(); opt.step()
        lin.eval()
        with torch.no_grad():
            vlog = lin(Xva)
            vloss = float(torch.nn.functional.cross_entropy(vlog, yva))  # CE only, matches deployed
            vacc = float((vlog.argmax(1) == yva).float().mean())
        if vloss < best["val_loss"]:
            best.update(val_loss=vloss, state={k: v.detach().clone() for k, v in lin.state_dict().items()},
                        epoch=ep, val_acc=vacc)
        if log_every and ep % log_every == 0:
            print(f"  [dcbm refit ep {ep}] train_loss={float(loss):.4f} val_loss={vloss:.4f} val_acc={vacc:.4f}", flush=True)
    lin.load_state_dict(best["state"])
    print(f"  [dcbm refit] best val_acc={best['val_acc']:.4f} @ep{best['epoch']}", flush=True)
    return lin.weight.detach(), lin.bias.detach(), {"clean_val_acc": best["val_acc"], "best_epoch": best["epoch"]}


def _build_reduced_glmsaga(kind, cbm_cfg, keep, seed, out: Path, dataset, device):
    """LF-CBM / PCBM reduced: subset native bank + refit sparse glm-saga head."""
    keep_t = torch.as_tensor(keep, dtype=torch.long)
    if kind == "lfcbm":
        from cbm.lfcbm import core as mod
        art = mod.load_artifacts(REPO_ROOT / cbm_cfg["model"], device="cpu")
        Wc = art["W_c"][keep_t].float()
        pm = art["proj_mean"].reshape(-1)[keep_t].float()
        ps = art["proj_std"].reshape(-1)[keep_t].float()
        concepts = [art["concepts"][i] for i in keep]
        mod.save_stage_a(out, Wc, pm, ps, concepts, {"reduced_from": cbm_cfg["model"]})
        Wc_d, pm_d, ps_d = Wc.to(device), pm.to(device), ps.to(device)

        def project(X):
            outs = []
            with torch.no_grad():
                for i in range(0, len(X), 100_000):
                    c = X[i:i+100_000].to(device).float() @ Wc_d.t()
                    outs.append(((c - pm_d) / ps_d).cpu())
            return torch.cat(outs)
    else:
        from cbm.pcbm import core as mod
        art = mod.load_artifacts(REPO_ROOT / cbm_cfg["model"], device="cpu")
        cavs = art["cavs"][keep_t].float()
        norms = art["norms"].reshape(-1)[keep_t].float()
        inter = art["intercepts"].reshape(-1)[keep_t].float()
        pm = art["proj_mean"].reshape(-1)[keep_t].float()
        ps = art["proj_std"].reshape(-1)[keep_t].float()
        concepts = [art["concepts"][i] for i in keep]
        mod.save_bank(out, cavs, inter, norms, concepts, {"reduced_from": cbm_cfg["model"], "bank": "mmL_reduced"})
        mod.save_proj_stats(out, pm.unsqueeze(0), ps.unsqueeze(0))
        cavs_d, norms_d, pm_d, ps_d = cavs.to(device), norms.to(device), pm.to(device), ps.to(device)

        def project(X):
            outs = []
            with torch.no_grad():
                for i in range(0, len(X), 100_000):
                    raw = (X[i:i+100_000].to(device).float() @ cavs_d.t()) / (norms_d ** 2)
                    outs.append(((raw - pm_d) / ps_d).cpu())
            return torch.cat(outs)

    _, Xtr, ytr, classes = clean_split(dataset, "train")
    _, Xva, yva, _ = clean_split(dataset, "val")
    rc = load_cfg()["refit"][cbm_cfg_key(kind, cbm_cfg)]
    W_g, b_g, meta = _glmsaga_fit(project(Xtr), ytr, project(Xva), yva,
                                  len(classes), rc, device)
    mod.save_head(out, W_g, b_g, meta)


def cbm_cfg_key(kind, cbm_cfg) -> str:
    """Config key under `refit:` — pcbm variant keeps its full name."""
    return "lfcbm" if kind == "lfcbm" else "pcbm_mmL"


def _glmsaga_fit(train_c, ytr, val_c, yva, n_classes, rc, device):
    """Faithful native glm-saga fit (single call — K=512 completes fast)."""
    from cbm.lfcbm.core import add_lfcbm_to_path
    add_lfcbm_to_path()
    from glm_saga.elasticnet import IndexedTensorDataset, glm_saga
    from torch.utils.data import DataLoader, TensorDataset
    lin = torch.nn.Linear(train_c.shape[1], n_classes).to(device)
    lin.weight.data.zero_(); lin.bias.data.zero_()
    loader = DataLoader(IndexedTensorDataset(train_c, ytr),
                        batch_size=int(rc["batch_size"]), shuffle=True)
    val_loader = DataLoader(TensorDataset(val_c, yva),
                            batch_size=int(rc["batch_size"]), shuffle=False)
    out = glm_saga(lin, loader, 0.1, int(rc["n_iters"]), float(rc.get("alpha", 0.99)),
                   epsilon=1, k=1, val_loader=val_loader, do_zero=False, verbose=1,
                   metadata={"max_reg": {"nongrouped": float(rc["lam"])}},
                   n_ex=len(train_c), n_classes=n_classes)
    params = out["path"][0]
    W_g, b_g = params["weight"], params["bias"]
    nnz = int((W_g.abs() > 1e-5).sum())
    return W_g, b_g, {"lam": float(rc["lam"]), "n_iters": int(rc["n_iters"]),
                      "metrics": params["metrics"], "nnz": nnz,
                      "sparsity": nnz / W_g.numel(), "head": "elasticnet_glmsaga_reduced"}


# =============================================================================
# Reduced-shim loading (downstream: adapt + eval)
# =============================================================================
def load_reduced_artifacts(cbm: str, cbm_cfg: dict, seed: int, device: str = "cpu") -> dict:
    d = base_dir(cbm, "robust512", seed)
    if cbm_cfg["kind"] == "dcbm":
        from cbm.dcbm.persistence import load_cbm_artifacts
        return load_cbm_artifacts(d, device=device)
    if cbm_cfg["kind"] == "lfcbm":
        from cbm.lfcbm import core as lf
        return lf.load_artifacts(d, device=device)
    from cbm.pcbm import core as pc
    return pc.load_artifacts(d, device=device)


def load_shim(cbm: str, cbm_cfg: dict, arm: str, seed: int, device: str = "cpu") -> CondaShim:
    """Arm-aware shim: full deployed bank (arm=full) or reduced bank (arm=robust512)."""
    if arm == "full":
        art = load_full_artifacts(cbm, cbm_cfg, device=device)
    else:
        art = load_reduced_artifacts(cbm, cbm_cfg, seed, device=device)
    return shim_from_artifacts(cbm_cfg["kind"], art, device=device)

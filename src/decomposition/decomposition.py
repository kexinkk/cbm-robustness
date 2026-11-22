"""Oracle-probe failure decomposition (added 2026-10-03).

For one cell, with oracle linear probes O fit on train features of the SAME
condition (clean→clean, corrupted→corrupted) and the deployed head D:

    D_cl − D_co =  [O_z,cl − O_z,co]                                 encoder loss
                 + [(O_z,co − O_c,co) − (O_z,cl − O_c,cl)]           concept-layer loss
                 + [(O_c,co − D_co)   − (O_c,cl − D_cl)]             readout misalignment

The identity telescopes exactly, so the three terms always sum to the drop.
z = CLIP global embedding, c = the family's concept activations (scaler input).
Each probe standardizes its own input with its own train statistics, so a probe
measures linear decodability, independent of the deployed scaler.
"""
from __future__ import annotations

import torch

from references.core import fit_logistic


def _standardize(Xtr: torch.Tensor, Xte: torch.Tensor):
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    return (Xtr - mu) / sd, (Xte - mu) / sd


def score(logits: torch.Tensor, y: torch.Tensor, metric: str = "acc") -> float:
    """Task score of logits. "acc" = top-1; "auroc" (binary skin sets, added 2026-10-07) =
    ROC-AUC with class 0 (malignant / melanoma, first in sorted order) as positive and
    logit_0 - logit_1 as the score. Both are bounded, so the decomposition identity holds."""
    logits, y = logits.float().cpu(), y.cpu()
    if metric == "acc":
        return float((logits.argmax(1) == y).float().mean())
    if metric == "auroc":
        from sklearn.metrics import roc_auc_score
        assert logits.shape[1] == 2, "auroc decomposition is defined for binary tasks"
        return float(roc_auc_score((y == 0).numpy(), (logits[:, 0] - logits[:, 1]).numpy()))
    raise ValueError(metric)


def probe_acc(Xtr, ytr, Xte, yte, n_classes: int, *, l2: float, seed: int,
              device: str, max_iter: int = 500, metric: str = "acc") -> float:
    Xtr, Xte = _standardize(Xtr.float(), Xte.float())
    W, b = fit_logistic(Xtr, ytr, n_classes, l2=l2, seed=seed, device=device, max_iter=max_iter)
    return score(Xte.to(device) @ W.t() + b, yte, metric)


def select_l2(Xtr, ytr, Xva, yva, n_classes: int, grid, *, device: str, seed: int = 0,
              metric: str = "acc") -> dict:
    """λ chosen once per (family, stage) on CLEAN train→val, then frozen for
    every corrupted cell (no corrupted val exists; avoids per-cell selection noise)."""
    scores = {float(l2): probe_acc(Xtr, ytr, Xva, yva, n_classes, l2=l2, seed=seed, device=device,
                                   metric=metric)
              for l2 in grid}
    best = max(scores, key=scores.get)
    return {"l2": best, "val_acc": scores, "metric": metric}


def terms(O_z_cl, O_z_co, O_c_cl, O_c_co, D_cl, D_co) -> dict:
    enc = O_z_cl - O_z_co
    con = (O_z_co - O_c_co) - (O_z_cl - O_c_cl)
    rd = (O_c_co - D_co) - (O_c_cl - D_cl)
    drop = D_cl - D_co
    assert abs(enc + con + rd - drop) < 1e-9, (enc, con, rd, drop)
    return {"drop": drop, "encoder_loss": enc, "concept_layer_loss": con,
            "readout_misalignment": rd}


# --- nonlinear probe (RQ1 R1-4 linearity check, added 2026-10-25) --------------------------
# Same protocol as the linear probe (own-train standardization, hyper-parameters chosen once on
# clean fit -> val and frozen, mean over probe seeds); only the probe family changes.

def fit_mlp(Xtr, ytr, n_classes: int, *, hidden: int, wd: float, epochs: int, seed: int,
            device: str, lr: float = 1e-3, batch: int | None = 512, dropout: float = 0.0) -> torch.nn.Module:
    """Dropout . Linear(d, hidden) . GELU . Dropout . Linear(hidden, C), AdamW + cosine to 0 over
    `epochs`. `batch=None` = full batch. Seed sets init, dropout masks and batch order.
    Dropout added 2026-10-25 (grid v2): without it the MLP stays below the linear probe on clean
    val (ImageNet best -0.0016, wd up to 10), so it would not be a wider reader."""
    torch.manual_seed(seed)
    X, y = Xtr.float().to(device), ytr.long().to(device)
    net = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(),
                              torch.nn.Dropout(dropout), torch.nn.Linear(hidden, n_classes)).to(device)
    bs = len(X) if batch is None else batch
    steps = epochs * -(-len(X) // bs)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0)
    g = torch.Generator(device=device).manual_seed(seed)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g, device=device)
        for k in range(0, len(X), bs):
            b = perm[k:k + bs]
            loss = torch.nn.functional.cross_entropy(net(X[b]), y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


def probe_acc_mlp(Xtr, ytr, Xte, yte, n_classes: int, *, hp: dict, seed: int, device: str,
                  metric: str = "acc") -> float:
    Xtr, Xte = _standardize(Xtr.float(), Xte.float())
    net = fit_mlp(Xtr, ytr, n_classes, hidden=hp["hidden"], wd=hp["wd"], epochs=hp["epochs"],
                  seed=seed, device=device, lr=hp["lr"], batch=hp["batch"], dropout=hp.get("dropout", 0.0))
    with torch.no_grad():
        logits = torch.cat([net(Xte[k:k + 8192].to(device)) for k in range(0, len(Xte), 8192)])
    return score(logits, yte, metric)


def select_mlp(Xtr, ytr, Xva, yva, n_classes: int, cfg: dict, *, device: str, seed: int = 0,
               metric: str = "acc") -> dict:
    """(wd, epochs, dropout) over cfg grids on CLEAN fit -> val, frozen for every cell (as `select_l2`)."""
    base = {"hidden": cfg["hidden"], "lr": cfg["lr"], "batch": cfg.get("batch")}
    scores = {}
    for wd in cfg["wd_grid"]:
        for ep in cfg["epochs_grid"]:
            for dr in cfg.get("dropout_grid", [0.0]):
                hp = {**base, "wd": float(wd), "epochs": int(ep), "dropout": float(dr)}
                scores[f"wd={wd:g},epochs={ep},dropout={dr:g}"] = (
                    hp, probe_acc_mlp(Xtr, ytr, Xva, yva, n_classes, hp=hp, seed=seed, device=device, metric=metric))
    best = max(scores, key=lambda k: scores[k][1])
    return {"hp": scores[best][0], "val": {k: v[1] for k, v in scores.items()}, "metric": metric}

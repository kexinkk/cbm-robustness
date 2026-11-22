"""J2 — re-fit StandardScaler + head on CLEAN train through the pooled bank.

Two conditions (both built per --seed):
  cab_max_refit  features = max-pool over {C0} ∪ {10 family copies} → softmax
  b0_refit       features = C0 alone → softmax   (recipe control for §6-0625)

Isolates the max-pool calibration shift from the copy idea: if frozen CAB-Max
regresses but cab_max_refit recovers, the head just needed re-standardising.
Recipe = the imagenet baseline short_sgd head fit (config `refit`).

Usage:  python refit_pooled.py --seed 0
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import exp_common as C  # noqa: E402
from cbm.dcbm.pipeline import stratified_sampler  # noqa: E402
from recovery.retrain.pooled import retrain_short_sgd  # noqa: E402
from common.seeding import set_all_seeds  # noqa: E402


def _pooled_softmax_acts(z: torch.Tensor, banks: list[torch.Tensor],
                         device: str, batch: int = 8192) -> torch.Tensor:
    """(N, K) softmax over the per-concept max across `banks`."""
    outs = []
    for s in range(0, z.shape[0], batch):
        zb = z[s:s + batch].to(device).float()
        raws = []
        for b in banks:
            b = b.to(device)
            normsq_t = (b ** 2).sum(dim=1, keepdim=True).t()
            raws.append((zb @ b.t()) / normsq_t)
        raw = torch.stack(raws, dim=0).max(dim=0).values
        outs.append(F.softmax(raw, dim=1).cpu())
    return torch.cat(outs, dim=0)


def _fit_and_save(condition: str, seed: int, feats: torch.Tensor,
                  labels: torch.Tensor, num_classes: int, rcfg: dict, device: str) -> float:
    scaler = StandardScaler().fit(feats.numpy())
    X = torch.from_numpy(scaler.transform(feats.numpy())).float()
    head = retrain_short_sgd(
        X, labels.long(), num_classes=num_classes,
        epochs=rcfg["sgd_epochs"], lr=rcfg["sgd_lr"],
        batch_size=rcfg["sgd_batch_size"], l2_reg=rcfg["l2_reg"],
        seed=seed, device=device,
    )
    with torch.no_grad():
        hdev = next(head.parameters()).device
        train_acc = float((head(X.to(hdev)).argmax(-1).cpu() == labels).float().mean())
    out = C.refit_dir(condition, seed)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    torch.save(head.state_dict(), out / "linear_head.pt")
    json.dump({"condition": condition, "seed": seed, "train_acc": train_acc,
               "num_classes": num_classes, "K": int(feats.shape[1])},
              open(out / "manifest.json", "w"), indent=1)
    return train_acc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    cfg = C.load_cfg()
    rcfg = cfg["refit"]
    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("GPU required for refit (short_sgd)")
    set_all_seeds(args.seed)

    # clean train subset (canonical class idx)
    cls_to_idx = C.canonical_cls_to_idx(cfg["dataset"])
    ids, emb, names = C.upstream_train_emb(cfg["dataset"])
    labels_full = torch.tensor([cls_to_idx[n] for n in names], dtype=torch.long)
    _, pick = stratified_sampler(ids, labels_full, n_per_class=rcfg["train_per_class"],
                                 n_classes=len(cls_to_idx), seed=args.seed)
    pos = torch.as_tensor(pick, dtype=torch.long)
    z, y = emb[pos].float(), labels_full[pos]
    num_classes = len(cls_to_idx)
    print(f"[refit] seed{args.seed}: train N={z.shape[0]} classes={num_classes}")

    C0 = C.frozen_artifacts(cfg, device="cpu")["centroids"].float()
    banks = C.load_copy_banks(cfg, args.seed, device="cpu")
    pool = [C0] + [banks[f] for f in cfg["families"]]

    t0 = time.time()
    acc_b0 = _fit_and_save("b0_refit", args.seed,
                           _pooled_softmax_acts(z, [C0], device), y, num_classes, rcfg, device)
    acc_max = _fit_and_save("cab_max_refit", args.seed,
                            _pooled_softmax_acts(z, pool, device), y, num_classes, rcfg, device)
    print(f"[refit] seed{args.seed}: b0_refit train_acc={acc_b0:.4f} "
          f"cab_max_refit train_acc={acc_max:.4f} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

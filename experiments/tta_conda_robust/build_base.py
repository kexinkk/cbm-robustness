"""Stage 1 — arm-2 base: robust-512 reduced bank + native-method head refit +
plain per-class source-stats (CSA metric), per (cbm, seed).

    python build_base.py --cbm lfcbm --seed 0
    python build_base.py --cbm dcbm --seed 0 --skip_existing

Writes:
    base/<cbm>/robust512/seed<s>/            native-schema reduced model dir + head
    source_stats/<cbm>/robust512/seed<s>.pt  {means, precisions, num_classes, K}

Source-stats = full per-class EmpiricalCovariance Mahalanobis (vanilla CONDA) on
the reduced-bank raw-projection scores. At K=512 (=CLIP dim) this is full-rank —
the regime where vanilla CSA is well-posed.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import exp_common as common  # noqa: E402
from recovery.conda.mahalanobis import sample_estimator  # noqa: E402


def build_source_stats(cbm: str, cbm_cfg: dict, arm: str, seed: int, dataset: str, device: str) -> Path:
    """Per-class empirical Mahalanobis on the arm's bank raw scores over clean train.
    arm=robust512 → (N, 512) full-rank; arm=full → (N, K_full) rank-deficient
    (the DCBM cond# ~6.7e11 failure-demo the paper reports)."""
    shim = common.load_shim(cbm, cbm_cfg, arm, seed, device=device).eval()
    _, Xtr, ytr, classes = common.clean_split(dataset, "train")
    feats = []
    with torch.no_grad():
        for i in range(0, len(Xtr), 100_000):
            feats.append(shim.bank_logits(Xtr[i:i+100_000].to(device)).cpu())
    feats = torch.cat(feats).numpy().astype(np.float32)          # (N, K) raw scores
    stats = sample_estimator(feats, ytr.numpy(), len(classes), estimator="empirical")
    conds = [float(np.linalg.cond(p)) for p in stats.precisions[:20]]
    out = common.source_stats_path(cbm, arm, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "means": [torch.from_numpy(m) for m in stats.means],
        "precisions": [torch.from_numpy(p) for p in stats.precisions],
        "num_classes": len(classes), "K": feats.shape[1],
        "estimator": "empirical", "pooled": False,
        "precision_cond_median": float(np.median(conds)), "seed": seed,
    }, out)
    print(f"[source_stats] {cbm} seed{seed} K={feats.shape[1]} "
          f"cond~{np.median(conds):.2e} → {out}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="robust512", choices=("robust512", "full"))
    ap.add_argument("--cbm", required=True, choices=("dcbm", "lfcbm", "pcbm_mmL"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--stats_only", action="store_true", help="skip reduced-bank build")
    args = ap.parse_args()
    cfg = common.load_cfg()
    cbm_cfg = cfg["cbms"][args.cbm]
    arm = args.arm
    arm_cfg = cfg["arms"][arm]
    dataset = cfg["dataset"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise SystemExit("build_base requires GPU (head refit + projections)")

    t0 = time.time()
    # Full arm reuses the deployed bank+head (no reduced-bank build); it needs only
    # per-class source-stats, and only for the CSA-demo CBM (LPA uses no source-stats).
    if arm == "robust512":
        bdir = common.base_dir(args.cbm, "robust512", args.seed)
        done = (bdir / "manifest.json").exists() or (bdir / "head_meta.json").exists()
        if not args.stats_only and not (args.skip_existing and done):
            common.build_reduced(args.cbm, cbm_cfg, arm_cfg, args.seed,
                                 dataset=dataset, device=device)
            print(f"[reduced] {args.cbm} seed{args.seed} → {bdir} ({time.time()-t0:.0f}s)", flush=True)
        elif done:
            print(f"[reduced] skip — exists {bdir}")

    sp = common.source_stats_path(args.cbm, arm, args.seed)
    if not (args.skip_existing and sp.exists()):
        build_source_stats(args.cbm, cbm_cfg, arm, args.seed, dataset, device)
    else:
        print(f"[source_stats] skip — exists {sp}")
    print(f"[build_base] arm={arm} {args.cbm} seed{args.seed} DONE ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

"""No-bottleneck reference line for effective robustness on CUB (RQ1; added 2026-10-04).

Effective robustness (Taori et al., NeurIPS'20) needs a baseline trend of corrupted vs clean
accuracy across many standard models. Our baseline is a family of plain linear heads on the
SAME frozen encoder features as the CBMs (no bottleneck), so the only thing a CBM adds is the
concept layer + its head. Clean accuracy is varied the standard way, by training-set size and
regularization:

    n_per_class in {1, 2, 5, 10, all}  x  L2 in {1e-4, 1e-3, 1e-2, 1e-1}
    draw seeds {0, 1, 2} for the subsampled sizes (all: seed 0; the fit is convex)

Every head: StandardScaler on its own train subset, multinomial logistic (L-BFGS, the LPR /
probe solver), scored on clean test + the 50 corrupted test cells. Zero-shot CLIP is NOT on
the line (it is the textbook effectively-robust model); it is reported as a separate point.

Encoders: openai (DCBM / LF-CBM / PCBM / SL-CBM / SALF-CBM reference) and laion (CFM).
Writes experiments/cub_failure_analysis/_shared/lp_reference_line_<encoder>.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch

from cbm.families import Family
from references.core import fit_logistic

HERE = Path(__file__).resolve().parent
CORRS = ["motion_blur", "gaussian_noise", "jpeg_compression", "fog", "random_pixel_dropout",
         "salt_and_pepper", "sparse_random_occlusion", "patch_masking", "row_column_dropout",
         "structured_pixel_dropout"]
SEVS = [1, 2, 3, 4, 5]
N_PER_CLASS = [1, 2, 5, 10, "all"]
L2S = [1e-4, 1e-3, 1e-2, 1e-1]
DRAW_SEEDS = [0, 1, 2]
FAMILY_OF = {"openai": "lp", "laion": "laion_lp"}


def subsample(y: torch.Tensor, n, seed: int) -> torch.Tensor:
    if n == "all":
        return torch.arange(len(y))
    g = torch.Generator().manual_seed(seed)
    idx = []
    for c in torch.unique(y):
        pool = torch.nonzero(y == c).flatten()
        idx.append(pool[torch.randperm(len(pool), generator=g)[:n]])
    return torch.cat(idx).sort().values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["openai", "laion"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         cwd=HERE).stdout.strip()
    for enc in args.encoders:
        F = Family("cub", FAMILY_OF[enc], device=args.device)
        _, Xtr, ytr = F.clean("train")
        ids_te, Xte, yte = F.clean("test")
        pos = {i: k for k, i in enumerate(ids_te)}
        cells = {"clean": Xte}
        for c in CORRS:
            for s in SEVS:
                ids, z = F.test_cell(c, s)
                order = torch.tensor([pos[i] for i in ids])
                Xc = torch.empty_like(Xte)
                Xc[order] = z.float()                      # align to the clean test order
                cells[f"{c}_s{s}"] = Xc
        n_cls = int(ytr.max()) + 1
        heads = []
        for n in N_PER_CLASS:
            for seed in (DRAW_SEEDS if n != "all" else [0]):
                sub = subsample(ytr, n, seed)
                X = Xtr[sub]
                mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-6
                for l2 in L2S:
                    W, b = fit_logistic((X - mu) / sd, ytr[sub], n_cls, l2=l2, seed=0, device=args.device)
                    acc = {}
                    with torch.no_grad():
                        for k, Xc in cells.items():
                            pred = (((Xc - mu) / sd).to(args.device) @ W.t() + b).argmax(1).cpu()
                            acc[k] = float((pred == yte).float().mean())
                    heads.append({"n_per_class": n, "draw_seed": seed, "l2": l2, "n_train": len(sub), "acc": acc})
                    mc = sum(v for k, v in acc.items() if k != "clean") / 50
                    print(f"{enc} n={n} seed={seed} l2={l2:g}: clean {acc['clean']:.4f} corr {mc:.4f}", flush=True)
        out = {"dataset": "cub", "encoder": enc, "family_features": FAMILY_OF[enc], "git_sha": sha,
               "grid": {"n_per_class": N_PER_CLASS, "l2": L2S, "draw_seeds": DRAW_SEEDS}, "heads": heads}
        od = HERE / "_shared"
        od.mkdir(exist_ok=True)
        (od / f"lp_reference_line_{enc}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

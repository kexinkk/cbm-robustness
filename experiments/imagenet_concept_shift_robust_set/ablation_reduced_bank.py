#!/usr/bin/env python
"""§3.4.4 validation ablation — reduced-bank refit (Option A, CPU-only).

For each robust-set size r, restrict the frozen bank to the top-r ROBUST concepts
(lowest `d_k` from §3.4.3's concept_shift_table.csv), RECOMPUTE the reduced-bank
concept activations a_r = softmax_r(z·C_rᵀ/‖C_r‖²) — softmax renormalized over the r
kept concepts — REFIT a linear head r→C on a held-out clean-TEST half, and evaluate
clean + corrupt (sev-3 mean) accuracy on the other half.

This is a genuine smaller-DCBM-bank experiment, superseding the head-column mask in
`run.py` §F (which kept the full-K softmax + original head and only zeroed weight
columns).

DATA NOTE: the propagation suite (clean_propagation + corrupt cells) is the ImageNet
50k TEST split (DCBM split = train 1,153,049 / val 128,118 / test 50,000; pair_gen.py).
No cached ViT train/val concept activations exist, so Option A refits the head on a
held-out half of that TEST set (fit on test-A, eval on test-B; never fit-on-eval) — an
honest within-distribution generalization check, but it fits on test, not train/val.
The proper train/val refit is Option B (needs a GPU extraction; deferred).

Producer for `ablation_reduced_bank.csv`; the notebook (§3.4.4) presents it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from datasets.paths import CHECKPOINT_DIR
from cbm.dcbm.persistence import load_cbm_artifacts
from cbm.dcbm.analysis import load_per_image_cell

HERE       = Path(__file__).resolve().parent
REPO       = HERE.parents[1]
CHECKPOINT = "imagenet_baseline"
PROP_ROOT  = REPO / "experiments/imagenet_c_propagation"
FAMILIES = ["fog", "gaussian_noise", "motion_blur", "patch_masking", "salt_and_pepper",
            "jpeg_compression", "row_column_dropout", "random_pixel_dropout",
            "sparse_random_occlusion", "structured_pixel_dropout"]
SEV      = 3
SEED     = 0
FIT_FRAC = 0.5           # clean-TEST half used to refit the head (test=50k; no train/val acts cached)
MAX_ITER = 200           # LogisticRegression (lbfgs, multinomial) cap


def main() -> None:
    torch.set_grad_enabled(False)
    (HERE / "figures").mkdir(parents=True, exist_ok=True)

    ckpt = CHECKPOINT_DIR / CHECKPOINT
    art  = load_cbm_artifacts(ckpt)
    C    = art["centroids"].float()                      # (K, D)
    K, D = C.shape
    SIZES = [25, 50, 100, 200, 400, 800, 1500, K]

    cdir = ckpt / "clean_propagation"
    EMB  = torch.load(cdir / "clip_emb.pt",  map_location="cpu").float()   # (N, D)
    LAB  = torch.load(cdir / "labels.pt",    map_location="cpu").long().numpy()   # (N,)
    _ids = torch.load(cdir / "image_ids.pt", map_location="cpu")
    IDS  = _ids.tolist() if isinstance(_ids, torch.Tensor) else list(_ids)
    POS  = {iid: i for i, iid in enumerate(IDS)}
    N    = EMB.shape[0]

    # robust ranking (most robust first) from the §3.4 shift table
    df   = pd.read_csv(HERE / "concept_shift_table.csv")
    rank = df.sort_values("d_k")["concept_id"].values.astype(int)

    # held-out TEST split: fit head on test-A, evaluate on test-B
    g    = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(N, generator=g).numpy()
    n_fit = int(N * FIT_FRAC)
    A, B  = perm[:n_fit], perm[n_fit:]
    print(f"K={K} D={D} N_test={N}  fit|test-A|={len(A)}  eval|test-B|={len(B)}  classes={len(np.unique(LAB))}")

    def acts_r(emb: torch.Tensor, keep: torch.Tensor) -> np.ndarray:
        Cr  = C[keep]                                    # (r, D)
        raw = (emb @ Cr.t()) / (Cr ** 2).sum(1)          # (n, r), per-concept /‖C_r‖²
        return torch.softmax(raw, dim=1).numpy()

    # corrupt sev-3 cells: align each cell's clip_emb to clean index order, keep B rows
    corrupt_embB = []
    for fam in FAMILIES:
        cell = load_per_image_cell(PROP_ROOT / f"{fam}_s{SEV}" / "per_image", fam, SEV)
        cids = cell["image_ids"]
        cids = cids.tolist() if isinstance(cids, torch.Tensor) else list(cids)
        idx  = np.array([POS[i] for i in cids])          # cell row -> clean position
        assert len(np.unique(idx)) == N, \
            f"{fam}_s{SEV}: cell covers {len(np.unique(idx))}/{N} clean rows — " \
            "torch.empty rows would be scored as garbage"
        eord = torch.empty(N, D); eord[idx] = cell["clip_emb"].float()
        corrupt_embB.append(eord[B].contiguous())        # (|B|, D)
        del cell, eord

    EMB_A, EMB_B = EMB[A].contiguous(), EMB[B].contiguous()
    LAB_A, LAB_B = LAB[A], LAB[B]

    rows = []
    for r in SIZES:
        keep = torch.tensor(rank[:r], dtype=torch.long)
        xA = acts_r(EMB_A, keep)
        sc = StandardScaler().fit(xA)
        clf = LogisticRegression(max_iter=MAX_ITER, n_jobs=-1, C=1.0)
        clf.fit(sc.transform(xA), LAB_A)

        clean = float(clf.score(sc.transform(acts_r(EMB_B, keep)), LAB_B))
        cor   = [float(clf.score(sc.transform(acts_r(eB, keep)), LAB_B)) for eB in corrupt_embB]
        rows.append({"r": int(r), "clean": clean, "corrupt": float(np.mean(cor)),
                     "corrupt_std": float(np.std(cor))})
        print(f"  r={r:>4}: clean={clean:.4f}  corrupt(sev3 mean)={np.mean(cor):.4f} ±{np.std(cor):.4f}")

    ab = pd.DataFrame(rows)
    ab.to_csv(HERE / "ablation_reduced_bank.csv", index=False)

    fig = plt.figure(figsize=(6, 4))
    plt.plot(ab["r"], ab["clean"], "o-", label="clean (test-B)")
    plt.plot(ab["r"], ab["corrupt"], "s-", label="corrupt (sev-3 mean, test-B)")
    plt.axhline(ab["clean"].iloc[-1], ls=":", c="gray")
    plt.axhline(ab["corrupt"].iloc[-1], ls=":", c="gray")
    plt.xscale("log"); plt.xlabel("robust-set size r (most-robust concepts kept)")
    plt.ylabel("accuracy"); plt.title("reduced bank (softmax_r) + refit head")
    plt.legend(); plt.tight_layout()
    fig.savefig(HERE / "figures/G_ablation_reduced_bank.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "method": "reduced_bank_testsplit_refit", "split_note": "fit/eval on halves of the 50k TEST set",
        "checkpoint": CHECKPOINT,
        "K": int(K), "sev": SEV, "seed": SEED, "fit_frac": FIT_FRAC,
        "fit_n": int(len(A)), "eval_n": int(len(B)), "max_iter": MAX_ITER,
        "sizes": [int(s) for s in SIZES],
        "clean":   list(map(float, ab["clean"])),
        "corrupt": list(map(float, ab["corrupt"])),
    }
    (HERE / "ablation_reduced_bank_summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote ablation_reduced_bank.csv + summary + figure to", HERE)


if __name__ == "__main__":
    main()

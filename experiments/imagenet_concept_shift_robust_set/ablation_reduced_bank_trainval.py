#!/usr/bin/env python
"""§3.4.4 validation ablation — reduced-bank refit (Option B, CPU-only).

The methodologically clean sibling of `ablation_reduced_bank.py` (Option A). Same
protocol — for each robust-set size r, restrict the frozen bank to the top-r ROBUST
concepts (lowest `d_k` from §3.4.3), recompute a_r = softmax_r(z·C_rᵀ/‖C_r‖²),
refit a linear head r→1000, evaluate clean + corrupt (sev-3 mean) accuracy — but the
head is refit on the held-out **val** split instead of a half of TEST. Fit and eval
are then fully disjoint splits, and eval runs on the *full* 50k test.

WHY THIS IS CPU-ONLY (the Option-A docstring said Option B "needs a GPU extract" —
superseded): the DCBM fork already cached full-image CLIP ViT-B/16 embeddings for all
splits at `$DCBM_REPO/data/Embeddings/images_ImageNet_{train,val,test}_CLIP-ViT-B16.torch`.
Verified 2026-07-01 that the cached test embeddings are the *identical* space to our
deployed `imagenet_baseline/clean_propagation/clip_emb.pt` (cos=1.0000, ‖·‖ ratio=1.0000
over 3000 shared images; only float16 vs float32 differs). So Option B loads the cached
val embeddings (128,118 held-out train images) and projects through the frozen bank on
CPU — no GPU, no ImageNet tarball staging, no fairshare fight.

SPLIT NOTE: DCBM's ImageNet split = train 1,153,049 / val 128,118 / test 50,000. The
val keys are `n01440764_*.JPEG` (held-out train images); test keys are the official
`ILSVRC2012_val_*.JPEG`. Disjoint by construction — the fit never sees a test image.

Producer for `ablation_reduced_bank_trainval.csv`; the notebook (§3.4.4) presents A vs B.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from datasets.paths import CHECKPOINT_DIR, REPO_ROOT
from cbm.dcbm.persistence import load_cbm_artifacts
from cbm.dcbm.analysis import load_per_image_cell

HERE       = Path(__file__).resolve().parent
REPO       = HERE.parents[1]
CHECKPOINT = "imagenet_baseline"
PROP_ROOT  = REPO / "experiments/imagenet_c_propagation"
# Cached ViT-B/16 embeddings live in the sibling DCBM fork, NOT our (workspace-symlinked,
# empty) data/Embeddings. Override with DCBM_REPO if the fork moves.
DCBM_EMB   = Path(os.environ.get("DCBM_REPO", REPO_ROOT.parent / "DCBM")) / "data/Embeddings"
VAL_EMB_FILE = "images_ImageNet_val_CLIP-ViT-B16.torch"    # 128,118 held-out train images

FAMILIES = ["fog", "gaussian_noise", "motion_blur", "patch_masking", "salt_and_pepper",
            "jpeg_compression", "row_column_dropout", "random_pixel_dropout",
            "sparse_random_occlusion", "structured_pixel_dropout"]
SEV      = 3
SEED     = 0
MAX_ITER = 200           # LogisticRegression (lbfgs, multinomial) cap — matches Option A


def main() -> None:
    torch.set_grad_enabled(False)
    (HERE / "figures").mkdir(parents=True, exist_ok=True)

    ckpt = CHECKPOINT_DIR / CHECKPOINT
    art  = load_cbm_artifacts(ckpt)
    C    = art["centroids"].float()                      # (K, D)
    K, D = C.shape
    SIZES = [50, 100, 200, 400, 800, 1200, 1600, K]

    # --- eval side: full 50k clean test + aligned labels (deployed space) ----
    cdir = ckpt / "clean_propagation"
    TEST_EMB = torch.load(cdir / "clip_emb.pt",  map_location="cpu").float()   # (50000, D)
    TEST_LAB = torch.load(cdir / "labels.pt",    map_location="cpu").long().numpy()
    _ids     = torch.load(cdir / "image_ids.pt", map_location="cpu")
    TEST_IDS = _ids.tolist() if isinstance(_ids, torch.Tensor) else list(_ids)
    POS      = {iid: i for i, iid in enumerate(TEST_IDS)}
    Nte      = TEST_EMB.shape[0]

    # --- wnid→index map, derived zero-assumption from (test ids, labels) + DCBM meta ---
    def nk(x: str) -> str:
        x = str(x)
        return x if x.endswith(".JPEG") else x + ".JPEG"

    dtest = torch.load(DCBM_EMB / "images_ImageNet_test_CLIP-ViT-B16.torch", map_location="cpu")
    w2i: dict[str, int] = {}
    for iid, y in zip(TEST_IDS, TEST_LAB):
        w2i[dtest[nk(iid)][1]] = int(y)
    assert sorted(w2i.values()) == list(range(len(w2i))), "wnid→idx not a clean bijection"
    del dtest

    # --- fit side: cached val embeddings (held-out train imgs; disjoint from test) ---
    dval = torch.load(DCBM_EMB / VAL_EMB_FILE, map_location="cpu")
    vkeys = list(dval.keys())
    VAL_EMB = torch.stack([dval[k][0].float() for k in vkeys])          # (Nval, D)
    VAL_LAB = np.array([w2i[dval[k][1]] for k in vkeys], dtype=np.int64)
    del dval
    assert VAL_EMB.shape[1] == D, f"val emb dim {VAL_EMB.shape[1]} != bank D {D}"

    # Optional class-stratified subsample of the fit set (FIT_N ~= per-class × 1000).
    # The lbfgs fit cost is n_samples × r-features × 1000-classes × iters, so trimming
    # the full 128k val to e.g. 42k (42/class) fits a tight wall-clock. Default: full val.
    FIT_N = int(os.environ.get("FIT_N", "0")) or None
    if FIT_N and FIT_N < VAL_EMB.shape[0]:
        classes = np.unique(VAL_LAB)
        per = max(1, FIT_N // len(classes))
        rng = np.random.default_rng(SEED)
        keep = np.concatenate([
            rng.choice(idx := np.where(VAL_LAB == c)[0], size=min(per, len(idx)), replace=False)
            for c in classes])
        VAL_EMB, VAL_LAB = VAL_EMB[keep], VAL_LAB[keep]
        print(f"stratified fit subsample: FIT_N={FIT_N} -> {len(keep)} ({per}/class)")
    Nval = VAL_EMB.shape[0]
    TAG  = f"_{Nval // 1000}k" if FIT_N else ""       # distinct artifacts for the subsampled run
    print(f"K={K} D={D}  fit|val|={Nval}  eval|test|={Nte}  classes={len(w2i)}  tag='{TAG}'")

    # robust ranking (most robust first = lowest d_k) from the §3.4 shift table
    df   = pd.read_csv(HERE / "concept_shift_table.csv")
    rank = df.sort_values("d_k")["concept_id"].values.astype(int)

    def acts_r(emb: torch.Tensor, keep: torch.Tensor) -> np.ndarray:
        Cr  = C[keep]                                    # (r, D)
        raw = (emb @ Cr.t()) / (Cr ** 2).sum(1)          # (n, r), per-concept /‖C_r‖²
        return torch.softmax(raw, dim=1).numpy()

    # corrupt sev-3 cells: eval on each cell's own images with aligned test labels
    corrupt_cells = []
    for fam in FAMILIES:
        cell = load_per_image_cell(PROP_ROOT / f"{fam}_s{SEV}" / "per_image", fam, SEV)
        cids = cell["image_ids"]
        cids = cids.tolist() if isinstance(cids, torch.Tensor) else list(cids)
        lab  = TEST_LAB[np.array([POS[i] for i in cids])]
        corrupt_cells.append((cell["clip_emb"].float().contiguous(), lab))
        del cell

    rows = []
    for r in SIZES:
        keep = torch.tensor(rank[:r], dtype=torch.long)
        xfit = acts_r(VAL_EMB, keep)
        sc   = StandardScaler().fit(xfit)
        clf  = LogisticRegression(max_iter=MAX_ITER, n_jobs=-1, C=1.0)
        clf.fit(sc.transform(xfit), VAL_LAB)

        clean = float(clf.score(sc.transform(acts_r(TEST_EMB, keep)), TEST_LAB))
        cor   = [float(clf.score(sc.transform(acts_r(e, keep)), lab)) for e, lab in corrupt_cells]
        rows.append({"r": int(r), "clean": clean, "corrupt": float(np.mean(cor)),
                     "corrupt_std": float(np.std(cor))})
        print(f"  r={r:>4}: clean={clean:.4f}  corrupt(sev3 mean)={np.mean(cor):.4f} ±{np.std(cor):.4f}")

    ab = pd.DataFrame(rows)
    ab.to_csv(HERE / f"ablation_reduced_bank_trainval{TAG}.csv", index=False)

    fig = plt.figure(figsize=(6, 4))
    plt.plot(ab["r"], ab["clean"], "o-", label="clean (test)")
    plt.plot(ab["r"], ab["corrupt"], "s-", label="corrupt (sev-3 mean, test)")
    plt.fill_between(ab["r"], ab["corrupt"] - ab["corrupt_std"], ab["corrupt"] + ab["corrupt_std"], alpha=.15)
    plt.axhline(ab["clean"].iloc[-1], ls=":", c="gray")
    plt.axhline(ab["corrupt"].iloc[-1], ls=":", c="gray")
    plt.xscale("log"); plt.xlabel("robust-set size r (most-robust concepts kept)")
    plt.ylabel("accuracy"); plt.title("reduced bank (softmax_r) + val-refit head")
    plt.legend(); plt.tight_layout()
    fig.savefig(HERE / f"figures/G_ablation_reduced_bank_trainval{TAG}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "method": "reduced_bank_val_refit",
        "split_note": f"fit on {Nval} held-out val ({'stratified subsample' if TAG else 'full'}), eval on full 50k test",
        "checkpoint": CHECKPOINT,
        "K": int(K), "sev": SEV, "seed": SEED,
        "fit_n": int(Nval), "eval_n": int(Nte), "max_iter": MAX_ITER,
        "val_emb_file": VAL_EMB_FILE,
        "sizes": [int(s) for s in SIZES],
        "clean":   list(map(float, ab["clean"])),
        "corrupt": list(map(float, ab["corrupt"])),
    }
    (HERE / f"ablation_reduced_bank_trainval{TAG}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote ablation_reduced_bank_trainval{TAG}.csv + summary + figure to", HERE)


if __name__ == "__main__":
    main()

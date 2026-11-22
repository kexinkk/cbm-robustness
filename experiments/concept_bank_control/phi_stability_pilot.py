"""φ-explanation-stability discrimination pilot (refocus risk #1).

Question: does a faithful, per-image *explanation-stability* metric DISCRIMINATE
the curated bank from norm-matched random banks under corruption? If curated ≈
random the interpretability-robustness pivot stalls (refocus 2026-05-29 §7.1).

Explanation = top concepts by contribution φ_{c,k} = W_{c,k}·scaler(a)_k for the
*clean-predicted* class c (fixed reference class → clean & corrupted φ are
comparable). Stability per image:
  - top-5 Jaccard(φ_clean, φ_corr)
  - Spearman(rank φ_clean, rank φ_corr) over all K concepts
Higher = the same concepts keep explaining the prediction under corruption.

Reuses the accuracy-control recipe verbatim (same banks, same head fit) so the
only change from the accuracy probe is the metric. No new CLIP forwards.

Usage: python phi_stability_pilot.py --dataset imagenet   (cifar10 too)
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datasets.paths import CHECKPOINT_DIR
from cbm.dcbm.persistence import load_cbm_artifacts
from cbm.dcbm.pipeline import (_read_upstream_emb, _resolve_dcbm_repo,
                                      _UPSTREAM_DATASET_NAME, _DEFAULT_MODEL_TAG as _UPSTREAM_MODEL_TAG)
from recovery.eval_grid import load_test_subset
from cbm.dcbm.bank_control import build_control_bank, fit_bank_head
from cbm.dcbm.bank_control.fit_and_eval import bank_activations

CELLS = [("gaussian_noise", 5), ("patch_masking", 5)]   # photometric (hard) vs occlusion (easy)
CONDITIONS = [("real", None), ("random_gaussian", 0), ("random_clip", 0)]
TEST_SUBSET = {"cifar10": dict(n_per_class=100, n_classes=10),
               "imagenet": dict(n_per_class=1, n_classes=1000)}
K_TOP = 5


def _spearman_rows(A: torch.Tensor, B: torch.Tensor) -> np.ndarray:
    """Per-row Spearman over the last dim (rank → Pearson)."""
    ra = A.argsort(1).argsort(1).float(); rb = B.argsort(1).argsort(1).float()
    ra = ra - ra.mean(1, keepdim=True); rb = rb - rb.mean(1, keepdim=True)
    num = (ra * rb).sum(1)
    den = ra.norm(dim=1) * rb.norm(dim=1) + 1e-12
    return (num / den).numpy()


def phi_stability(clean_emb, corr_emb, bank, scaler, head, labels):
    a_c = bank_activations(clean_emb, bank); a_o = bank_activations(corr_emb, bank)
    Xc = torch.from_numpy(scaler.transform(a_c.numpy())).float()
    Xo = torch.from_numpy(scaler.transform(a_o.numpy())).float()
    logits_c = head(Xc); logits_o = head(Xo)
    pred_c = logits_c.argmax(1); pred_o = logits_o.argmax(1)
    W = head.linear.weight.detach()                      # (C, K)
    Wc = W[pred_c]                                       # (N, K) — clean-pred class row
    phi_c = Wc * Xc; phi_o = Wc * Xo                     # contributions, same class & scaler
    tk_c = phi_c.topk(K_TOP, 1).indices; tk_o = phi_o.topk(K_TOP, 1).indices
    jacc = np.array([len(set(a.tolist()) & set(b.tolist())) /
                     len(set(a.tolist()) | set(b.tolist()))
                     for a, b in zip(tk_c, tk_o)])
    spear = _spearman_rows(phi_c, phi_o)
    correct = (pred_c == labels).numpy()
    flip = (pred_o != pred_c).numpy()
    return dict(jacc=jacc, spear=spear, correct=correct, flip=flip,
                clean_acc=float(correct.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cifar10", "imagenet"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(); ds = args.dataset
    method = "logreg" if ds == "cifar10" else "short_sgd"
    per_class = 1000 if ds == "cifar10" else 100

    t0 = time.time()
    artifacts = load_cbm_artifacts(CHECKPOINT_DIR / f"{ds}_baseline", device="cpu")
    centroids = artifacts["centroids"].float(); K, D = centroids.shape
    repo = _resolve_dcbm_repo(None)
    tp = repo / "data" / "Embeddings" / f"images_{_UPSTREAM_DATASET_NAME[ds]}_test_{_UPSTREAM_MODEL_TAG}.torch"
    _, _, test_names = _read_upstream_emb(tp)
    cls_to_idx = {c: i for i, c in enumerate(sorted(set(test_names)))}
    num_classes = len(cls_to_idx)

    subset = load_test_subset(ds, artifacts, device="cpu", **TEST_SUBSET[ds])
    # train embeddings (reuse run.py loader logic inline)
    from run import load_train  # same dir
    train_emb, train_labels = load_train(ds, cls_to_idx=cls_to_idx, per_class=per_class, seed=42)
    cache = REPO_ROOT / "data" / "post_hoc_adaptation" / "test_clip_emb" / ds
    cell_emb = {}
    for corr, sev in CELLS:
        blob = torch.load(cache / f"{corr}_sev{sev}.pt", map_location="cpu")
        assert list(blob["image_ids"]) == list(subset.image_ids), f"{corr}_sev{sev} misaligned"
        cell_emb[(corr, sev)] = blob["clip_emb"].float()
    print(f"[{ds}] K={K} C={num_classes} train={tuple(train_emb.shape)} "
          f"test={len(subset.image_ids)} | load {time.time()-t0:.1f}s", flush=True)

    out = {"dataset": ds, "K": K, "num_classes": num_classes, "K_top": K_TOP, "results": []}
    for kind, seed in CONDITIONS:
        bank = build_control_bank(kind, real_centroids=centroids, train_emb=train_emb,
                                  seed=seed if seed is not None else 0)
        scaler, head = fit_bank_head(train_emb, train_labels, bank, num_classes=num_classes,
                                     method=method, seed=42, device=args.device)
        head = head.to("cpu").eval()  # project on CPU tensors below
        for (corr, sev), ce in cell_emb.items():
            r = phi_stability(subset.clean_clip_emb, ce, bank, scaler, head, subset.labels)
            cc = r["correct"]
            rec = {"condition": kind, "seed": seed, "corruption": corr, "severity": sev,
                   "clean_acc": round(r["clean_acc"], 4),
                   "jaccard_mean": round(float(r["jacc"].mean()), 4),
                   "spearman_mean": round(float(r["spear"].mean()), 4),
                   # restrict to clean-correct images (cleaner explanation-stability signal)
                   "jaccard_mean_correct": round(float(r["jacc"][cc].mean()), 4),
                   "spearman_mean_correct": round(float(r["spear"][cc].mean()), 4),
                   "flip_rate": round(float(r["flip"].mean()), 4),
                   "n_correct": int(cc.sum())}
            out["results"].append(rec)
            print(f"  {kind:16s} {corr:18s} s{sev} | jacc={rec['jaccard_mean']:.3f} "
                  f"spear={rec['spearman_mean']:.3f} (correct: j={rec['jaccard_mean_correct']:.3f} "
                  f"sp={rec['spearman_mean_correct']:.3f}) acc={rec['clean_acc']:.3f}", flush=True)

    outp = HERE / f"{ds}" / "phi_stability_pilot.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=1)
    # discrimination summary
    print(f"\n=== {ds} DISCRIMINATION (curated vs random, top-5 Jaccard on clean-correct) ===", flush=True)
    by = {}
    for r in out["results"]:
        by.setdefault(r["corruption"], {})[r["condition"]] = r["jaccard_mean_correct"]
    for corr, d in by.items():
        real = d.get("real"); rg = d.get("random_gaussian"); rc = d.get("random_clip")
        gap = None if (real is None or rg is None) else round(real - rg, 4)
        print(f"  {corr:18s} real={real}  rand_gauss={rg}  rand_clip={rc}  (real−gauss={gap})", flush=True)
    print(f"\n[{ds}] done {time.time()-t0:.1f}s -> {outp}", flush=True)


if __name__ == "__main__":
    main()

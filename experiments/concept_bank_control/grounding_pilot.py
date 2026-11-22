"""Semantic-grounding discrimination pilot (refocus 2026-05-29 §3 axis 2).

The stability pilot showed explanation *stability* does NOT favour the curated
bank (random real-image centroids are as stable). Stability ≠ grounding: a random
bank can be *stably meaningless*. This pilot tests the axis where the curated bank
should separate — do the **top-cited concepts mean the class**?

Grounding of a cited concept k to class c = cos(centroid_k, CLIP-text["a photo of
a {c}"]) — segcrop↔text alignment (refocus §3). Per image (clean-correct), with
true label y:
  G_clean = mean_{k∈topφ_clean} cos(C_k, T_y)     (cited concepts on clean)
  G_corr  = mean_{k∈topφ_corr } cos(C_k, T_y)     (cited concepts under corruption)
  chance  = mean_k cos(C_k, T_y)                  (the bank's grounding floor)
  LIFT    = G − chance   ← confound-controlled: cancels the CLIP modality-gap
                            offset and the bank's overall norm/sharpness.

Hypothesis: curated LIFT > 0 (head cites class-relevant concepts); random LIFT ≈ 0
(centroids carry no class semantics). Discrimination = curated_lift − random_lift,
and whether curated's lift SURVIVES corruption (G_corr).

Reuses the accuracy-control recipe verbatim. Usage: --dataset {cifar10,imagenet}.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datasets.paths import CHECKPOINT_DIR
from cbm.dcbm.persistence import load_cbm_artifacts
from cbm.dcbm.pipeline import (_read_upstream_emb, _resolve_dcbm_repo,
                                      _UPSTREAM_DATASET_NAME, _DEFAULT_MODEL_TAG)
from recovery.eval_grid import load_test_subset
from cbm.dcbm.bank_control import build_control_bank, fit_bank_head
from cbm.dcbm.bank_control.fit_and_eval import bank_activations
from datasets.imagenet_labels import resolve_wnids

CELLS = [("gaussian_noise", 5), ("patch_masking", 5)]
CONDITIONS = [("real", None), ("random_gaussian", 0), ("random_clip", 0)]
TEST_SUBSET = {"cifar10": dict(n_per_class=100, n_classes=10),
               "imagenet": dict(n_per_class=1, n_classes=1000)}
K_TOP = 5


def class_text_embeddings(sorted_classes, dataset, device):
    """CLIP-text embeddings for each class index (head output order), normalized."""
    import clip
    model, _ = clip.load("ViT-B/16", device=device); model.eval()
    names = resolve_wnids(sorted_classes) if dataset == "imagenet" else sorted_classes
    prompts = [f"a photo of a {n.replace('_', ' ')}" for n in names]
    embs = []
    with torch.no_grad():
        for s in range(0, len(prompts), 256):
            tok = clip.tokenize(prompts[s:s + 256]).to(device)
            embs.append(model.encode_text(tok).float().cpu())
    return F.normalize(torch.cat(embs), dim=-1)          # (C, D)


def grounding(clean_emb, corr_emb, bank, scaler, head, labels, G_kc):
    """G_kc: (K, C) cos(centroid_k, text_c). Returns per-image grounding arrays."""
    a_c = bank_activations(clean_emb, bank); a_o = bank_activations(corr_emb, bank)
    Xc = torch.from_numpy(scaler.transform(a_c.numpy())).float()
    Xo = torch.from_numpy(scaler.transform(a_o.numpy())).float()
    pred_c = head(Xc).argmax(1); pred_o = head(Xo).argmax(1)
    W = head.linear.weight.detach()
    phi_c = W[pred_c] * Xc; phi_o = W[pred_o] * Xo        # contributions for each's own pred class
    tk_c = phi_c.topk(K_TOP, 1).indices; tk_o = phi_o.topk(K_TOP, 1).indices
    y = labels                                            # ground-truth class per image
    Gy = G_kc[:, y].t()                                   # (N, K) grounding of every concept to true class
    g_clean = Gy.gather(1, tk_c).mean(1).numpy()          # cited-clean concepts → true class
    g_corr = Gy.gather(1, tk_o).mean(1).numpy()           # cited-corrupt concepts → true class
    chance = Gy.mean(1).numpy()                           # bank floor for that class
    correct = (pred_c == labels).numpy(); flip = (pred_o != pred_c).numpy()
    return dict(g_clean=g_clean, g_corr=g_corr, chance=chance, correct=correct, flip=flip,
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
    tp = repo / "data" / "Embeddings" / f"images_{_UPSTREAM_DATASET_NAME[ds]}_test_{_DEFAULT_MODEL_TAG}.torch"
    _, _, test_names = _read_upstream_emb(tp)
    sorted_classes = sorted(set(test_names))
    cls_to_idx = {c: i for i, c in enumerate(sorted_classes)}
    num_classes = len(cls_to_idx)

    subset = load_test_subset(ds, artifacts, device="cpu", **TEST_SUBSET[ds])
    from run import load_train
    train_emb, train_labels = load_train(ds, cls_to_idx=cls_to_idx, per_class=per_class, seed=42)
    cache = REPO_ROOT / "data" / "post_hoc_adaptation" / "test_clip_emb" / ds
    cell_emb = {}
    for corr, sev in CELLS:
        blob = torch.load(cache / f"{corr}_sev{sev}.pt", map_location="cpu")
        assert list(blob["image_ids"]) == list(subset.image_ids)
        cell_emb[(corr, sev)] = blob["clip_emb"].float()

    T = class_text_embeddings(sorted_classes, ds, args.device)   # (C, D) normalized
    print(f"[{ds}] K={K} C={num_classes} train={tuple(train_emb.shape)} "
          f"test={len(subset.image_ids)} | text-emb done | load {time.time()-t0:.1f}s", flush=True)

    out = {"dataset": ds, "K": K, "num_classes": num_classes, "K_top": K_TOP, "results": []}
    for kind, seed in CONDITIONS:
        bank = build_control_bank(kind, real_centroids=centroids, train_emb=train_emb,
                                  seed=seed if seed is not None else 0)
        scaler, head = fit_bank_head(train_emb, train_labels, bank, num_classes=num_classes,
                                     method=method, seed=42, device=args.device)
        head = head.to("cpu").eval()
        Cn = F.normalize(bank.float(), dim=-1)                 # (K, D)
        G_kc = Cn @ T.t()                                      # (K, C) cos(centroid, class-text)
        for (corr, sev), ce in cell_emb.items():
            r = grounding(subset.clean_clip_emb, ce, bank, scaler, head, subset.labels, G_kc)
            cc = r["correct"]
            rec = {"condition": kind, "seed": seed, "corruption": corr, "severity": sev,
                   "clean_acc": round(r["clean_acc"], 4),
                   "g_clean": round(float(r["g_clean"][cc].mean()), 4),
                   "g_corr": round(float(r["g_corr"][cc].mean()), 4),
                   "chance": round(float(r["chance"][cc].mean()), 4),
                   "lift_clean": round(float((r["g_clean"][cc] - r["chance"][cc]).mean()), 4),
                   "lift_corr": round(float((r["g_corr"][cc] - r["chance"][cc]).mean()), 4),
                   "n_correct": int(cc.sum())}
            out["results"].append(rec)
            print(f"  {kind:16s} {corr:18s} s{sev} | G_clean={rec['g_clean']:.3f} "
                  f"G_corr={rec['g_corr']:.3f} chance={rec['chance']:.3f} || "
                  f"LIFT clean={rec['lift_clean']:+.3f} corr={rec['lift_corr']:+.3f}", flush=True)

    outp = HERE / ds / "grounding_pilot.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=1)
    print(f"\n=== {ds} GROUNDING DISCRIMINATION (lift = cited − bank-floor; >0 = head cites class-relevant concepts) ===", flush=True)
    by = {}
    for r in out["results"]:
        by.setdefault(r["corruption"], {})[r["condition"]] = (r["lift_clean"], r["lift_corr"])
    for corr, d in by.items():
        print(f"  {corr}:", flush=True)
        for cond in ("real", "random_gaussian", "random_clip"):
            if cond in d:
                lc, lo = d[cond]
                print(f"    {cond:16s} lift_clean={lc:+.3f}  lift_corr={lo:+.3f}", flush=True)
    print(f"\n[{ds}] done {time.time()-t0:.1f}s -> {outp}", flush=True)


if __name__ == "__main__":
    main()

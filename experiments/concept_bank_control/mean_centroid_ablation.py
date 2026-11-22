"""Mean-vs-median centroid ablation (does the non-default choice change the
interpretability-control conclusion?).

Rebuilds the bank through the exact baseline path (build_cbm → load_concepts →
cluster_image_concepts) with seed 0 + the baseline n_clusters, so the K-means
clustering is identical to the canonical bank. Captures cluster *members* BEFORE
centroid_concepts, then derives:
  - median bank (medoid) — verified against the saved centroids.pt (clustering OK?)
  - mean   bank (average) — the ablation

Then runs both interpretability pilots (φ-explanation stability + semantic
grounding) for {curated_median, curated_mean} vs random_clip / random_gaussian.
Question: does 'curated ≈ random_clip' hold under MEAN as it did under MEDIAN?

Usage: python mean_centroid_ablation.py --dataset {cifar10,imagenet}
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(HERE))  # for run / pilot imports

from datasets.paths import CHECKPOINT_DIR
from cbm.dcbm.persistence import load_cbm_artifacts
from cbm.dcbm.bridge import build_cbm
from cbm.dcbm.pipeline import (_read_upstream_emb, _resolve_dcbm_repo,
                                      _UPSTREAM_DATASET_NAME, _DEFAULT_MODEL_TAG as _UPSTREAM_MODEL_TAG)
from recovery.eval_grid import load_test_subset
from cbm.dcbm.bank_control import build_control_bank, fit_bank_head
from phi_stability_pilot import phi_stability
from grounding_pilot import grounding, class_text_embeddings
from run import load_train

CELLS = [("gaussian_noise", 5), ("patch_masking", 5)]
N_CLUSTERS = {"cifar10": 1024, "imagenet": 2048}   # baseline best-cell request
TEST_SUBSET = {"cifar10": dict(n_per_class=100, n_classes=10),
               "imagenet": dict(n_per_class=1, n_classes=1000)}


def medoid(M):  # upstream centroid_method=='median' logic: member L1-nearest the per-dim median
    med = np.median(M, axis=0)
    return M[np.argmin(np.abs(M - med).sum(1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cifar10", "imagenet"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(); ds = args.dataset
    DCBM_REPO = _resolve_dcbm_repo(None)
    method = "logreg" if ds == "cifar10" else "short_sgd"
    per_class = 1000 if ds == "cifar10" else 100
    t0 = time.time()

    # --- rebuild clusters via the canonical path (seed 0, same n_clusters) ---
    cfg = yaml.safe_load((REPO_ROOT / "experiments" / f"{ds}_baseline" / "config.yaml").read_text())
    cfg["device"] = args.device
    cbm = build_cbm(cfg=cfg, seed=0, dcbm_repo=DCBM_REPO)
    cbm.load_concepts(
        segment_path=str(DCBM_REPO / "data" / "Segments") + "/",
        segmentation_technique=cfg["segmentation_technique"], concept_name=cfg["concept_name"],
        selected_image_concepts=str(DCBM_REPO / "data" / "Embeddings" / "subsets"),
        concept_per_class=cfg["concept_per_class"], crop=cfg["crop"],
    )
    cbm.cluster_image_concepts(clustering_method=cfg["cluster_method"], n_clusters=N_CLUSTERS[ds])
    # upstream stores per-cluster member embeddings in `clustered_concepts_all`
    # (raw, un-normalized — clustering itself is on L2-normalized embeddings, KMeans random_state=42)
    members = {k: np.asarray(v, dtype=np.float32) for k, v in cbm.clustered_concepts_all.items()}
    keys = list(members)
    median_bank = torch.from_numpy(np.stack([medoid(members[k]) for k in keys])).float()
    mean_bank = torch.from_numpy(np.stack([members[k].mean(0) for k in keys])).float()
    K = median_bank.shape[0]
    print(f"[{ds}] rebuilt K={K} clusters | sizes min/med/max="
          f"{min(len(members[k]) for k in keys)}/{int(np.median([len(members[k]) for k in keys]))}/"
          f"{max(len(members[k]) for k in keys)} | {time.time()-t0:.1f}s", flush=True)

    # --- verify median reproduction against the saved canonical bank ---
    saved = load_cbm_artifacts(CHECKPOINT_DIR / f"{ds}_baseline")["centroids"].float()
    sim = (F.normalize(median_bank, dim=1) @ F.normalize(saved, dim=1).t()).max(1).values
    print(f"[{ds}] median-reproduction vs saved centroids.pt: "
          f"nearest-cosine min={sim.min():.4f} mean={sim.mean():.4f} "
          f"(>0.999 ⇒ same clustering)", flush=True)
    cos_mm = (F.normalize(mean_bank, dim=1) * F.normalize(median_bank, dim=1)).sum(1)
    print(f"[{ds}] mean-vs-median per-concept cosine: mean={cos_mm.mean():.4f} "
          f"min={cos_mm.min():.4f} (how different the two banks are)", flush=True)

    # --- metric scaffolding (reuse pilot infra) ---
    tp = DCBM_REPO / "data" / "Embeddings" / f"images_{_UPSTREAM_DATASET_NAME[ds]}_test_{_UPSTREAM_MODEL_TAG}.torch"
    _, _, test_names = _read_upstream_emb(tp)
    sorted_classes = sorted(set(test_names)); cls_to_idx = {c: i for i, c in enumerate(sorted_classes)}
    C = len(cls_to_idx)
    art = load_cbm_artifacts(CHECKPOINT_DIR / f"{ds}_baseline")
    subset = load_test_subset(ds, art, device="cpu", **TEST_SUBSET[ds])
    train_emb, train_labels = load_train(ds, cls_to_idx=cls_to_idx, per_class=per_class, seed=42)
    cache = REPO_ROOT / "data" / "post_hoc_adaptation" / "test_clip_emb" / ds
    cell_emb = {(c, s): torch.load(cache / f"{c}_sev{s}.pt", map_location="cpu")["clip_emb"].float()
                for c, s in CELLS}
    T = class_text_embeddings(sorted_classes, ds, args.device)

    banks = {
        "curated_median": median_bank, "curated_mean": mean_bank,
        "random_clip": build_control_bank("random_clip", real_centroids=median_bank,
                                           train_emb=train_emb, seed=0),
        "random_gaussian": build_control_bank("random_gaussian", real_centroids=median_bank,
                                              train_emb=train_emb, seed=0),
    }
    out = {"dataset": ds, "K": K, "median_repro_mincos": float(sim.min()),
           "mean_median_cos_mean": float(cos_mm.mean()), "results": []}
    for name, bank in banks.items():
        scaler, head = fit_bank_head(train_emb, train_labels, bank, num_classes=C,
                                     method=method, seed=42, device=args.device)
        head = head.to("cpu").eval()
        G_kc = F.normalize(bank.float(), dim=-1) @ T.t()
        for (corr, sev), ce in cell_emb.items():
            s = phi_stability(subset.clean_clip_emb, ce, bank, scaler, head, subset.labels)
            g = grounding(subset.clean_clip_emb, ce, bank, scaler, head, subset.labels, G_kc)
            cc = s["correct"]
            rec = {"bank": name, "corruption": corr,
                   "clean_acc": round(s["clean_acc"], 4),
                   "jaccard": round(float(s["jacc"][cc].mean()), 4),
                   "lift_clean": round(float((g["g_clean"][cc] - g["chance"][cc]).mean()), 4),
                   "lift_corr": round(float((g["g_corr"][cc] - g["chance"][cc]).mean()), 4)}
            out["results"].append(rec)
            print(f"  {name:16s} {corr:18s} | acc={rec['clean_acc']:.3f} "
                  f"jacc={rec['jaccard']:.3f} lift_clean={rec['lift_clean']:+.3f} "
                  f"lift_corr={rec['lift_corr']:+.3f}", flush=True)

    outp = HERE / ds / "mean_centroid_ablation.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=1)
    print(f"\n=== {ds} ABLATION VERDICT — does 'curated ≈ random_clip' survive under MEAN? ===", flush=True)
    for corr in [c for c, _ in CELLS]:
        d = {r["bank"]: r for r in out["results"] if r["corruption"] == corr}
        print(f"  {corr}: jaccard  med={d['curated_median']['jaccard']:.3f} "
              f"mean={d['curated_mean']['jaccard']:.3f} clip={d['random_clip']['jaccard']:.3f} | "
              f"grounding lift_clean med={d['curated_median']['lift_clean']:+.3f} "
              f"mean={d['curated_mean']['lift_clean']:+.3f} clip={d['random_clip']['lift_clean']:+.3f}",
              flush=True)
    print(f"\n[{ds}] done {time.time()-t0:.1f}s -> {outp}", flush=True)


if __name__ == "__main__":
    main()

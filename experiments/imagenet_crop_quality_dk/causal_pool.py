#!/usr/bin/env python
"""Rep-crop (n=1) causal crop-resolution test of run_causal.py, re-done for a chosen shift pool.

--pool disjoint : concepts selected by the disjoint-pool d_k (imagenet_dk_disjoint_pool), d_k' scored on the same
                  50/class corrupted-train pool (data/post_hoc_adaptation_xfamily/train_clip_emb/imagenet, the seeded
                  cells available on the rented GPU instance: severities 1, 3, 5). The frozen centroid of every treated
                  concept is scored on the same cells (arm "frozen"), so before/after use one estimator.
--pool test     : the original test-split setting (concept_shift_robust_set table, imagenet_c_propagation cells);
                  reproduces causal_dk_table_repcrop.csv as a check of the medoid-crop source.
Medoid crops are read from data/checkpoints/imagenet_baseline/centroid_crops/c<k>.jpg (= the bank's representative
crop per concept); CLIP ViT-B/16 on CPU; R=50 per arm; target short side = run_causal's 16 px (kept fixed so only
the ranking changes). Writes causal_dk_table_repcrop_<pool>.csv + summary_causal_repcrop_<pool>.json. 2026-11-23.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; sys.path.insert(0, str(REPO / "src"))
from loaders.paths import CHECKPOINT_DIR
from cbm.dcbm.persistence import load_cbm_artifacts
CORRS = ["fog", "gaussian_noise", "motion_blur", "patch_masking", "salt_and_pepper", "jpeg_compression",
         "row_column_dropout", "random_pixel_dropout", "sparse_random_occlusion", "structured_pixel_dropout"]
SEVS = [1, 2, 3, 4, 5]; R = 50; TARGET = 16.0
TABLE = {"test": REPO / "experiments/imagenet_concept_shift_robust_set/concept_shift_table.csv",
         "disjoint": REPO / "experiments/imagenet_dk_disjoint_pool/dcbm_concept_shift_table.csv"}

def pool_cells(pool):
    """yield (clean_z (n,512), corrupt_z (n,512)) per (corr, sev), paired by image id."""
    if pool == "disjoint":
        from cbm.lfcbm.core import load_emb_split
        root = REPO / "data/post_hoc_adaptation_xfamily/train_clip_emb/imagenet"
        ids, X, _, _ = load_emb_split("imagenet", "train"); row = {i: k for k, i in enumerate(ids)}
        first = torch.load(root / "fog_sev1.pt", map_location="cpu"); pid = list(first["ids"])
        clean = X[torch.tensor([row[i] for i in pid])].float()
        for c in CORRS:
            for s in [1, 3, 5]:
                d = torch.load(root / f"{c}_sev{s}.pt", map_location="cpu"); assert list(d["ids"]) == pid
                yield c, s, clean, d["clip_emb"].float()
    else:
        from cbm.dcbm.analysis import load_per_image_cell
        cdir = CHECKPOINT_DIR / "imagenet_baseline/clean_propagation"
        clean_all = torch.load(cdir / "clip_emb.pt", map_location="cpu").float()
        ids = torch.load(cdir / "image_ids.pt", map_location="cpu"); ids = ids.tolist() if torch.is_tensor(ids) else list(ids)
        pos = {i: k for k, i in enumerate(ids)}
        for c in CORRS:
            for s in SEVS:
                cell = load_per_image_cell(REPO / f"experiments/imagenet_c_propagation/{c}_s{s}/per_image", c, s)
                cid = cell["image_ids"]; cid = cid.tolist() if torch.is_tensor(cid) else list(cid)
                yield c, s, clean_all[torch.tensor([pos[i] for i in cid])], cell["clip_emb"].float()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pool", choices=["test", "disjoint"], required=True); a = ap.parse_args()
    torch.set_grad_enabled(False)
    import clip; from PIL import Image
    dk = pd.read_csv(TABLE[a.pool]).sort_values("concept_id")["d_k"].values
    order = np.argsort(dk); robust = order[:R]; mid = order[len(order) // 2 - R // 2: len(order) // 2 - R // 2 + R]
    model, pre = clip.load("ViT-B/16", device="cpu"); model.eval()
    crops = CHECKPOINT_DIR / "imagenet_baseline/centroid_crops"
    def down(im):
        w, h = im.size; m = min(w, h)
        if m <= TARGET: return im
        sc = TARGET / m; return im.resize((max(1, round(w * sc)), max(1, round(h * sc))), Image.BICUBIC)
    C = load_cbm_artifacts(CHECKPOINT_DIR / "imagenet_baseline")["centroids"].float().numpy()
    rows = [(int(k), "frozen", C[int(k)]) for k in np.concatenate([robust, mid])]   # before-value on this pool
    for arm, concepts, degrade in [("intervention", robust, True), ("control", robust, False), ("general", mid, True)]:
        for k in concepts:
            im = Image.open(crops / f"c{int(k)}.jpg").convert("RGB")
            if degrade: im = down(im)
            e = model.encode_image(pre(im).unsqueeze(0)).float()[0].numpy()
            rows.append((int(k), arm, e))
    cents = torch.tensor(np.stack([r[2] for r in rows])); nsq = (cents ** 2).sum(1)
    acc = np.zeros(len(rows)); n = 0
    for c, s, zc, zx in pool_cells(a.pool):
        acc += ((zx @ cents.t()) / nsq - (zc @ cents.t()) / nsq).abs().mean(0).numpy(); n += 1
        print(f"cell {c} s{s} done", flush=True)
    dk_new = acc / n
    out = pd.DataFrame({"concept_id": [r[0] for r in rows], "arm": [r[1] for r in rows],
                        "d_k_orig": dk[[r[0] for r in rows]], "d_k_new": dk_new})
    out.to_csv(HERE / f"causal_dk_table_repcrop_{a.pool}.csv", index=False)
    fro = out[out.arm == "frozen"].set_index("concept_id").d_k_new
    out["d_k_frozen_pool"] = out.concept_id.map(fro)
    med = out.groupby("arm").agg(d_k_orig_med=("d_k_orig", "median"), d_k_new_med=("d_k_new", "median"), frozen_pool_med=("d_k_frozen_pool", "median"), n=("concept_id", "size"))
    m = lambda arm: float(out[out.arm == arm].d_k_new.median())
    summ = {"pool": a.pool, "R": R, "target_min_side": TARGET, "by_arm": med.round(4).reset_index().to_dict("records"),
            "intervention_minus_control_median": round(m("intervention") - m("control"), 4),
            "control_minus_orig_median": round(m("control") - float(out[out.arm == "control"].d_k_orig.median()), 4),
            "general_minus_orig_median": round(m("general") - float(out[out.arm == "general"].d_k_orig.median()), 4),
            "intervention_minus_orig_median": round(m("intervention") - float(out[out.arm == "intervention"].d_k_orig.median()), 4),
            "intervention_minus_frozenpool_median": round(m("intervention") - float(out[out.arm == "intervention"].d_k_frozen_pool.median()), 4),
            "general_minus_frozenpool_median": round(m("general") - float(out[out.arm == "general"].d_k_frozen_pool.median()), 4),
            "control_minus_frozenpool_median": round(m("control") - float(out[out.arm == "control"].d_k_frozen_pool.median()), 4)}
    (HERE / f"summary_causal_repcrop_{a.pool}.json").write_text(json.dumps(summ, indent=2))
    print(med.round(4).to_string()); print(json.dumps({k: v for k, v in summ.items() if k != "by_arm"}))

if __name__ == "__main__":
    main()

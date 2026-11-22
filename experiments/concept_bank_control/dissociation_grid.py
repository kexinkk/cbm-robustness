"""Accuracy-recovery vs explanation-recovery — full grid, two adapters.

Hardens dissociation_pilot.py: 10 corruptions × 5 severities × 2 datasets, for the
two best adapters — S3-V1 (source-available, one sev3 head, all cells) and
CONDA-LPA (source-free TTA, per-cell head). All heads are pre-saved → forward-only.

Per cell, on the set the adapter FIXES (B0 wrong under corruption → adapter right):
  expl_recovery = J(E_clean, E_adapt)   damage = J(E_clean, E_b0)
  ground_lift_{clean,adapt} = cos(cited concepts, true-class text) − bank floor
Reference: the clean baseline's explanation (the interpretability the model promised).
φ_{c,k}=W_{c,k}·scaler(a)_k for the TRUE class. Output: tidy JSON for the notebook.

Usage: python dissociation_grid.py --dataset {cifar10,imagenet}
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(HERE))
from datasets.paths import CHECKPOINT_DIR
from cbm.dcbm.persistence import load_cbm_artifacts
from cbm.dcbm.pipeline import (_read_upstream_emb, _resolve_dcbm_repo,
                                      _UPSTREAM_DATASET_NAME, _DEFAULT_MODEL_TAG)
from recovery.eval_grid import load_test_subset
from cbm.dcbm.bank_control.fit_and_eval import bank_activations
from grounding_pilot import class_text_embeddings

CORRUPTIONS = ["motion_blur", "gaussian_noise", "jpeg_compression", "fog",
               "random_pixel_dropout", "salt_and_pepper", "sparse_random_occlusion",
               "patch_masking", "row_column_dropout", "structured_pixel_dropout"]
OCCLUSION = {"sparse_random_occlusion", "patch_masking", "row_column_dropout", "structured_pixel_dropout"}
SEVS = [1, 2, 3, 4, 5]
TEST_SUBSET = {"cifar10": dict(n_per_class=100, n_classes=10),
               "imagenet": dict(n_per_class=1, n_classes=1000)}
KT = 5
PHA = REPO / "experiments" / "post_hoc_adaptation"


def Wb(state_or_module):
    """Extract (W, b) from a LinearProbe module, a {linear.weight,...} or {weight,...} state-dict."""
    if hasattr(state_or_module, "linear"):
        return state_or_module.linear.weight.detach(), state_or_module.linear.bias.detach()
    sd = state_or_module
    if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
    wk = "linear.weight" if "linear.weight" in sd else "weight"
    bk = "linear.bias" if "linear.bias" in sd else "bias"
    return sd[wk].float(), sd[bk].float()


def topphi(X, W, b, y):
    """logits, preds, top-K φ-concept indices for the true class y."""
    logits = X @ W.t() + b
    phi = W[y] * X                                  # (N,K) contribution for true class
    return logits.argmax(1), phi.topk(KT, 1).indices


def jac(A, B):
    return np.array([len(set(a.tolist()) & set(b.tolist())) / len(set(a.tolist()) | set(b.tolist()))
                     for a, b in zip(A, B)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cifar10", "imagenet"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(); ds = a.dataset
    art = load_cbm_artifacts(CHECKPOINT_DIR / f"{ds}_baseline", device="cpu")
    bank, scaler = art["centroids"].float(), art["scaler"]
    Wc, bc = Wb(art["linear_head"])                 # clean / B0 head
    Wv1, bv1 = Wb(torch.load(PHA / "v1" / ds / "sev3" / "head.pt", map_location="cpu", weights_only=False))
    # Concept-transform adapters (keep B0 head, transform the acts):
    #   CR (s2_v1): closed-form recovery W_r on post-softmax acts, pre-scaler.
    #   CSA (conda, pooled+shrink): per-cell K×K proj on pre-softmax bank logits.
    W_r = torch.load(PHA / "recovery" / ds / "single" / "W_r.pt", map_location="cpu")["W_r"].float()
    norms_sq_t = (bank ** 2).sum(dim=1, keepdim=True).t()      # (1,K) for CSA pre-softmax logits
    csa_dir = PHA / "conda" / ds / "csa_pooled_shrink03"

    tp = _resolve_dcbm_repo(None) / "data" / "Embeddings" / f"images_{_UPSTREAM_DATASET_NAME[ds]}_test_{_DEFAULT_MODEL_TAG}.torch"
    _, _, names = _read_upstream_emb(tp); sorted_classes = sorted(set(names))
    subset = load_test_subset(ds, art, device="cpu", **TEST_SUBSET[ds]); y = subset.labels
    T = class_text_embeddings(sorted_classes, ds, a.device)
    Gy = (F.normalize(bank, dim=-1) @ T.t())[:, y].t()      # (N,K) concept↔true-class cos
    chance = Gy.mean(1).numpy()
    cache = REPO / "data" / "post_hoc_adaptation" / "test_clip_emb" / ds

    Xclean = torch.from_numpy(scaler.transform(bank_activations(subset.clean_clip_emb, bank).numpy())).float()
    pred_clean, E_clean = topphi(Xclean, Wc, bc, y)
    clean_ok = (pred_clean == y).numpy()
    g_clean_all = Gy.gather(1, E_clean).mean(1).numpy()     # per-image grounding of clean explanation (mean over top-K)

    rows = []
    for corr in CORRUPTIONS:
        fam = "occlusion" if corr in OCCLUSION else "photometric"
        for sev in SEVS:
            ce = torch.load(cache / f"{corr}_sev{sev}.pt", map_location="cpu")["clip_emb"].float()
            a_corr = bank_activations(ce, bank)                       # post-softmax (N,K)
            Xc = torch.from_numpy(scaler.transform(a_corr.numpy())).float()
            pred_b0, E_b0 = topphi(Xc, Wc, bc, y)
            g_b0_all = Gy.gather(1, E_b0).mean(1).numpy()    # grounding of the corrupted (un-adapted) explanation
            # --- adapter predictions + explanations -------------------------
            adapters = {}
            # Head-swap (discriminative, stage 3): transform head, keep acts Xc.
            adapters["s3_v1"] = topphi(Xc, Wv1, bv1, y)                          # LPR
            lpa_p = PHA / "conda" / ds / "lpa" / f"{corr}_sev{sev}" / "head.pt"
            if lpa_p.exists():
                Wl, bl = Wb(torch.load(lpa_p, map_location="cpu", weights_only=False))
                adapters["conda_lpa"] = topphi(Xc, Wl, bl, y)                    # CONDA-LPA
            # Concept-transform (stage 2): transform acts, keep B0 head (Wc, bc).
            X_cr = torch.from_numpy(scaler.transform((a_corr @ W_r).numpy())).float()
            adapters["cr_s2_v1"] = topphi(X_cr, Wc, bc, y)                       # CR (reconstructive)
            proj_p = csa_dir / f"{corr}_sev{sev}" / "proj.pt"
            if proj_p.exists():
                projw = torch.load(proj_p, map_location="cpu")["weight"].float()
                raw = (ce.float() @ bank.t()) / norms_sq_t                       # pre-softmax logits
                a_csa = F.softmax(raw @ projw.t(), dim=1)                        # K×K proj then softmax
                X_csa = torch.from_numpy(scaler.transform(a_csa.numpy())).float()
                adapters["conda_csa"] = topphi(X_csa, Wc, bc, y)                 # CSA (discriminative)
            for adapter, (pred_a, E_a) in adapters.items():
                rec = clean_ok & (pred_b0 != y).numpy() & (pred_a == y).numpy()
                n = int(rec.sum())
                g_a = Gy.gather(1, E_a).mean(1).numpy()
                rows.append({
                    "dataset": ds, "adapter": adapter, "corruption": corr, "family": fam, "severity": sev,
                    "n_recovered": n,
                    "b0_corr_acc": round(float((pred_b0 == y).numpy()[clean_ok].mean()), 4),
                    "adapt_corr_acc": round(float((pred_a == y).numpy()[clean_ok].mean()), 4),
                    "expl_recovery": round(float(jac(E_clean[rec], E_a[rec]).mean()), 4) if n else None,
                    "damage": round(float(jac(E_clean[rec], E_b0[rec]).mean()), 4) if n else None,
                    "ground_lift_clean": round(float((g_clean_all[rec] - chance[rec]).mean()), 4) if n else None,
                    "ground_lift_b0": round(float((g_b0_all[rec] - chance[rec]).mean()), 4) if n else None,
                    "ground_lift_adapt": round(float((g_a[rec] - chance[rec]).mean()), 4) if n else None,
                })
    out = {"dataset": ds, "K_top": KT, "rows": rows}
    outp = HERE / ds / "dissociation_grid.json"; outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=1)

    # console summary: per adapter × family, mean over cells with n_recovered>=10
    import statistics as st
    print(f"\n=== {ds} — accuracy recovers, explanation does not (mean over cells, n_rec>=10) ===")
    print("    adapters: s3_v1=LPR  conda_lpa=CONDA-LPA  cr_s2_v1=CR(reconstructive)  conda_csa=CSA(discriminative)")
    for adapter in ["s3_v1", "conda_lpa", "cr_s2_v1", "conda_csa"]:
        for fam in ["occlusion", "photometric"]:
            sel = [r for r in rows if r["adapter"] == adapter and r["family"] == fam and (r["n_recovered"] or 0) >= 10]
            if not sel: continue
            b0 = st.mean(r["b0_corr_acc"] for r in sel); ad = st.mean(r["adapt_corr_acc"] for r in sel)
            er = st.mean(r["expl_recovery"] for r in sel); dm = st.mean(r["damage"] for r in sel)
            gc = st.mean(r["ground_lift_clean"] for r in sel); ga = st.mean(r["ground_lift_adapt"] for r in sel)
            gb = st.mean(r["ground_lift_b0"] for r in sel)
            print(f"  {adapter:10s} {fam:12s} ({len(sel):2d} cells) | acc {b0:.3f}->{ad:.3f} (+{ad-b0:.3f}) | "
                  f"expl-rec {er:.3f} vs dmg {dm:.3f} (Δ={er-dm:+.3f}) | ground clean {gc:+.3f} b0 {gb:+.3f} adapt {ga:+.3f}")
    print(f"[{ds}] -> {outp}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""§3.4.6 gate — is the concept shift STRUCTURED (concept-specific) or GENERAL?

The v2 capacity-matched validation (§3.4.5, `ablation_capacity_matched.py`) only makes
sense if the per-concept shift `d_k` is *concept-specific* — some concepts genuinely move
more than others, so "keep the robust ones" is a meaningful selection. The null hypothesis
that would sink the whole robust-set story: the shift is *general* — a single global
`‖z‖`-temperature mode that displaces ALL K concept scores near-uniformly, in which case
ranking concepts by `d_k` is arbitrary and the two v2 arms coincide by construction.

This is the cheap gate we run FIRST, on cached dumps only (no GPU / CLIP / SAM2), before
spending the v2 KMeans sweep. It builds the per-image shift matrix

    Δ(x) = raw_corrupt(x) − raw_clean(x)  ∈ ℝ^K,   raw_k = z·C_kᵀ/‖C_k‖²   (pre-softmax)

pooled over the 10 families at sev-3 (subsampled per family), and asks how the shift
distributes across the K=2048 concept axes:

  • eigenspectrum of the second-moment  S = Δᵀ Δ / n  (systematic + correlated fluctuation)
      → frac_top1 = λ₁/Σλ,  participation ratio PR = (Σλ)²/Σλ²  (effective # of modes)
  • top eigenvector v₁ uniformity: cos(v₁, 𝟙)  and effective support  1/Σ v₁⁴  (÷K)
      → a global temperature mode is ~uniform (cos≈1, support≈K)
  • per-concept shift magnitude  m_k = mean_x |Δ_k(x)|  vs the frozen `d_k` ranking
      → Spearman(m_k, d_k) ≈ 1 sanity-checks the pooled sev-3 shift reproduces d_k
  • CV of m_k across concepts  → heterogeneity (structured ⇒ high CV)

VERDICT (heuristic, author decides): STRUCTURED (GO) when PR ≫ 1, frac_top1 small, v₁ far
from uniform, and m_k heterogeneous; GENERAL (STOP) when frac_top1≈1, PR≈1, v₁≈uniform.

v2 — SOFTMAX-INVARIANT residual. The v1 verdict above gates on the raw-score shift, but
softmax(raw + c·𝟙) == softmax(raw): a per-image uniform offset of all K scores is exactly
invisible to the deployed head. The 2026-07-01 run's dominant mode is ~uniform
(cos(v₁,𝟙)=0.97), i.e. v1 STOPped on a component the pipeline is invariant to. So v2 asks
the question the pipeline actually feels, two ways:

  • Δ⊥ — each Δ row projected off 𝟙 (the softmax-invariant direction removed); spectrum,
    per-concept m_k⊥, and cos(v₁⊥, mean-clean-raw profile) — the latter flags a residual
    *temperature* mode (raw scaled per image ⇒ Δ ∝ raw_clean), which softmax also largely
    absorbs into confidence rather than rank.
  • Δa = softmax(raw_corrupt) − softmax(raw_clean) — the literal head-input shift (rows sum
    to 0 by construction, so the uniform mode is gone for free); spectrum + per-concept m_k^a.

verdict_v2 applies the v1 thresholds to the Δ⊥ spectrum. m_k⊥ / m_k^a are saved as candidate
robustness rankings for the §3.4.5 arm B (note: sev-3-derived ⇒ exploratory only; the
leakage-free ranking for the sev-3 eval is dk_hold3 from shift_grids.npz).

v3 — μ⊥ MECHANISM (post-hoc to the §3.4.5 selection result; persisted 2026-07-18, first
derived in the 2026-07-08 session). Explains why d_k carries selection signal although it
is uncorrelated with the residual-*magnitude* ranking m_k⊥ (Spearman ≈ 0.09 above): the
per-image uniform offsets c(x) are mostly one-signed, so |c + w_k| ≈ |c| + sign(c)·w_k and
d_k = mean|Δ_k| inherits the SIGNED systematic residual μ⊥ = mean Δ⊥ (Spearman(d_k, μ⊥)).
The dominant softmax-visible mode v₁⊥ is essentially μ⊥ itself (cos), and μ⊥'s energy
concentrates in the high-d_k concepts — pruning them amputates the mode.

Producer for `shift_covariance.npz` + `shift_covariance_summary.json`; §3.4.6 presents it.
CPU-only, mirrors `ablation_reduced_bank_trainval.py`'s loading conventions.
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
from scipy.stats import spearmanr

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
# per-family cap on the pooled shift set — keeps Δ (n×K float32) and the K×K second
# moment cheap while staying ≫ K for a non-degenerate spectrum. 0 = use every image.
SUBSAMPLE = int(os.environ.get("SUBSAMPLE", "4000"))


def main() -> None:
    torch.set_grad_enabled(False)
    (HERE / "figures").mkdir(parents=True, exist_ok=True)

    ckpt = CHECKPOINT_DIR / CHECKPOINT
    art  = load_cbm_artifacts(ckpt)
    C    = art["centroids"].float()                      # (K, D)
    K, D = C.shape
    NORMSQ = (C ** 2).sum(1, keepdim=True).t()           # (1, K)

    def raw_from_emb(z):
        return (z @ C.t()) / NORMSQ                      # (n, K) pre-softmax per-concept score

    # clean reference (deployed space) + id→row map
    cdir      = ckpt / "clean_propagation"
    CLEAN_EMB = torch.load(cdir / "clip_emb.pt",   map_location="cpu").float()   # (N, D)
    _ids      = torch.load(cdir / "image_ids.pt",  map_location="cpu")
    CLEAN_IDS = _ids.tolist() if isinstance(_ids, torch.Tensor) else list(_ids)
    POS       = {iid: i for i, iid in enumerate(CLEAN_IDS)}
    CLEAN_RAW = raw_from_emb(CLEAN_EMB)                   # (N, K)

    rng = np.random.default_rng(SEED)

    # --- pooled per-image shift Δ over the 10 sev-3 families -----------------
    deltas, deltas_soft, clean_rows = [], [], []
    for fam in FAMILIES:
        pdir = PROP_ROOT / f"{fam}_s{SEV}" / "per_image"
        cell = load_per_image_cell(pdir, fam, SEV)
        cids = cell["image_ids"]
        cids = cids.tolist() if isinstance(cids, torch.Tensor) else list(cids)
        idx  = torch.tensor([POS[i] for i in cids], dtype=torch.long)
        cl_r = CLEAN_RAW.index_select(0, idx)            # (n, K) clean raw, aligned
        cr   = raw_from_emb(cell["clip_emb"].float())    # (n, K) corrupt raw
        if SUBSAMPLE and cr.shape[0] > SUBSAMPLE:
            sel = torch.from_numpy(rng.choice(cr.shape[0], size=SUBSAMPLE, replace=False))
            cl_r, cr = cl_r.index_select(0, sel), cr.index_select(0, sel)
        deltas.append((cr - cl_r).numpy().astype(np.float32))
        deltas_soft.append((torch.softmax(cr, 1) - torch.softmax(cl_r, 1)).numpy().astype(np.float32))
        clean_rows.append(cl_r.numpy().astype(np.float32))
        print(f"  {fam:>25}: n={deltas[-1].shape[0]}", flush=True)
        del cell, cr, cl_r
    D_shift = np.concatenate(deltas, 0)                  # (n_pool, K) raw-score shift
    A_shift = np.concatenate(deltas_soft, 0)             # (n_pool, K) head-input shift
    R_clean = np.concatenate(clean_rows, 0)              # (n_pool, K) clean raw (temp-mode probe)
    del deltas, deltas_soft, clean_rows
    n = D_shift.shape[0]
    print(f"pooled shift: n={n}  K={K}", flush=True)

    # --- second-moment spectrum (systematic + correlated fluctuation) -------
    mu    = D_shift.mean(0)                               # (K,) systematic mean shift
    S     = (D_shift.T @ D_shift) / n                     # (K, K) uncentered second moment
    Sc    = np.cov(D_shift, rowvar=False)                 # (K, K) centered covariance
    evS,  VS  = np.linalg.eigh(S);  order = evS[::-1];   VS = VS[:, ::-1]
    evSc      = np.linalg.eigvalsh(Sc)[::-1]
    lam   = np.clip(order, 0, None)
    lam_c = np.clip(evSc,  0, None)

    def frac_top1(l):  return float(l[0] / l.sum())
    def part_ratio(l): return float(l.sum() ** 2 / (l ** 2).sum())     # effective # of modes

    v1        = VS[:, 0]
    cos_unif  = float(abs(v1 @ (np.ones(K) / np.sqrt(K))))             # 1 ⇒ uniform (global) mode
    eff_supp  = float(1.0 / (v1 ** 4).sum())                          # 1..K; K ⇒ uniform loadings

    # --- per-concept shift magnitude vs frozen d_k ranking ------------------
    m_k = np.abs(D_shift).mean(0)                         # (K,) pooled |Δ| per concept
    cv  = float(m_k.std() / m_k.mean())                  # heterogeneity across concepts
    dfk = pd.read_csv(HERE / "concept_shift_table.csv").sort_values("concept_id")
    d_k = dfk["d_k"].values
    rho = float(spearmanr(m_k, d_k)[0])                  # ≈1 ⇒ pooled sev-3 reproduces d_k

    structured = (part_ratio(lam) > 20) and (frac_top1(lam) < 0.5) and (cos_unif < 0.5)
    verdict = "STRUCTURED (GO — concept-specific shift)" if structured else \
              "GENERAL / near-global mode (STOP — inspect before v2)"

    # --- v2: softmax-invariant residual Δ⊥ + head-input shift Δa -------------
    u      = (np.ones(K) / np.sqrt(K)).astype(np.float32)
    D_perp = D_shift - np.outer(D_shift @ u, u)          # per-image uniform mode removed

    def spectrum(M):
        ev, V = np.linalg.eigh((M.T @ M) / M.shape[0])
        return np.clip(ev[::-1], 0, None), V[:, ::-1][:, 0]

    lam_p, v1_p = spectrum(D_perp)
    lam_a, v1_a = spectrum(A_shift)

    # temperature-mode probe: Δ ∝ raw_clean ⇒ v1⊥ aligns with the mean clean raw
    # profile (uniform-removed). softmax turns that mode into confidence, not rank.
    mu_raw   = R_clean.mean(0); mu_raw -= mu_raw.mean()
    cos_temp = float(abs(v1_p @ (mu_raw / np.linalg.norm(mu_raw))))

    m_k_perp = np.abs(D_perp).mean(0)
    m_k_soft = np.abs(A_shift).mean(0)
    cv_perp, cv_soft = (float(m.std() / m.mean()) for m in (m_k_perp, m_k_soft))
    rho_perp = float(spearmanr(m_k_perp, d_k)[0])
    rho_soft = float(spearmanr(m_k_soft, d_k)[0])

    structured_v2 = (part_ratio(lam_p) > 20) and (frac_top1(lam_p) < 0.5)
    verdict_v2 = ("STRUCTURED after uniform removal (GO — softmax-relevant shift is "
                  "concept-specific)") if structured_v2 else \
                 ("GENERAL even after uniform removal (STOP — residual is one mode; "
                  f"temperature-aligned={cos_temp:.2f})")

    # --- v3: μ⊥ mechanism — why the d_k ranking carries selection signal ------
    offs      = D_shift.mean(1)                          # (n,) per-image uniform offset coeff
    frac_pos  = float((offs > 0).mean())
    mu_perp   = (mu - mu.mean()).astype(np.float64)      # systematic residual shift mean Δ⊥
    rho_mu    = float(spearmanr(d_k, mu_perp)[0])        # signed μ⊥, not |μ⊥|
    cos_v1mu  = float(abs(v1_p @ (mu_perp / np.linalg.norm(mu_perp))))
    order_dk  = np.argsort(d_k)[::-1]                    # highest-d_k first (the pruned set)
    energy    = mu_perp ** 2
    energy_topk = {f"top{kk}": float(energy[order_dk[:kk]].sum() / energy.sum())
                   for kk in (200, 400, 800)}

    summary = {
        "checkpoint": CHECKPOINT, "K": int(K), "D": int(D), "sev": SEV,
        "seed": SEED, "subsample_per_family": SUBSAMPLE, "n_pooled": int(n),
        "second_moment": {"frac_top1": frac_top1(lam), "participation_ratio": part_ratio(lam)},
        "centered_cov":  {"frac_top1": frac_top1(lam_c), "participation_ratio": part_ratio(lam_c)},
        "top_mode": {"cos_uniform": cos_unif, "eff_support": eff_supp, "eff_support_frac": eff_supp / K},
        "per_concept": {"cv_shift_mag": cv, "spearman_mk_vs_dk": rho,
                        "mk_min": float(m_k.min()), "mk_max": float(m_k.max())},
        "verdict": verdict,
        "residual_uniform_removed": {
            "frac_top1": frac_top1(lam_p), "participation_ratio": part_ratio(lam_p),
            "var_kept_frac": float(lam_p.sum() / lam.sum()),   # softmax-visible share of Δ
            "cos_v1_tempmode": cos_temp,
            "cv_shift_mag": cv_perp, "spearman_mkperp_vs_dk": rho_perp},
        "postsoftmax": {
            "frac_top1": frac_top1(lam_a), "participation_ratio": part_ratio(lam_a),
            "cv_shift_mag": cv_soft, "spearman_mksoft_vs_dk": rho_soft},
        "verdict_v2": verdict_v2,
        "mu_perp_mechanism": {
            "frac_offset_positive": frac_pos,
            "spearman_dk_vs_mu_perp_signed": rho_mu,
            "cos_v1perp_mu_perp": cos_v1mu,
            "mu_perp_energy_frac_in_top_dk": energy_topk},
    }
    (HERE / "shift_covariance_summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(HERE / "shift_covariance.npz",
                        eig_secondmoment=lam, eig_centered=lam_c,
                        mu=mu.astype(np.float32), m_k=m_k.astype(np.float32),
                        v1=v1.astype(np.float32), d_k=d_k.astype(np.float32),
                        eig_perp=lam_p, v1_perp=v1_p.astype(np.float32),
                        m_k_perp=m_k_perp.astype(np.float32),
                        eig_soft=lam_a, v1_soft=v1_a.astype(np.float32),
                        m_k_soft=m_k_soft.astype(np.float32),
                        mu_perp=mu_perp.astype(np.float32))

    # --- figures ------------------------------------------------------------
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    cum = np.cumsum(lam) / lam.sum()
    ax[0, 0].plot(np.arange(1, min(200, K) + 1), lam[:200], "o-", ms=3)
    ax[0, 0].set_yscale("log"); ax[0, 0].set_xlabel("mode"); ax[0, 0].set_ylabel("eigenvalue")
    ax[0, 0].set_title(f"raw-shift spectrum (v1)\nfrac_top1={frac_top1(lam):.3f}  PR={part_ratio(lam):.0f}")
    ax[0, 1].plot(np.arange(1, min(200, K) + 1), cum[:200], "-")
    ax[0, 1].axhline(0.9, ls=":", c="gray"); ax[0, 1].set_xlabel("# modes"); ax[0, 1].set_ylabel("cum. var. frac")
    ax[0, 1].set_title(f"top mode: cos(v1,𝟙)={cos_unif:.2f}  eff.supp={eff_supp:.0f}/{K}")
    ax[0, 2].scatter(d_k, m_k, s=3, alpha=.25)
    ax[0, 2].set_xlabel("frozen d_k"); ax[0, 2].set_ylabel("pooled sev-3 mean |Δ_k|")
    ax[0, 2].set_title(f"per-concept heterogeneity\nCV={cv:.2f}  Spearman(m_k,d_k)={rho:.2f}")
    ax[1, 0].plot(np.arange(1, min(200, K) + 1), lam_p[:200], "o-", ms=3, c="C1")
    ax[1, 0].set_yscale("log"); ax[1, 0].set_xlabel("mode"); ax[1, 0].set_ylabel("eigenvalue")
    ax[1, 0].set_title(f"Δ⊥ spectrum (uniform mode removed)\nfrac_top1={frac_top1(lam_p):.3f}  "
                       f"PR={part_ratio(lam_p):.0f}  temp-align={cos_temp:.2f}")
    ax[1, 1].plot(np.arange(1, min(200, K) + 1), lam_a[:200], "o-", ms=3, c="C2")
    ax[1, 1].set_yscale("log"); ax[1, 1].set_xlabel("mode"); ax[1, 1].set_ylabel("eigenvalue")
    ax[1, 1].set_title(f"Δa spectrum (post-softmax head input)\nfrac_top1={frac_top1(lam_a):.3f}  "
                       f"PR={part_ratio(lam_a):.0f}")
    ax[1, 2].scatter(d_k, m_k_perp, s=3, alpha=.25, c="C1")
    ax[1, 2].set_xlabel("frozen d_k"); ax[1, 2].set_ylabel("mean |Δ⊥_k|")
    ax[1, 2].set_title(f"residual heterogeneity\nCV={cv_perp:.2f}  Spearman(m_k⊥,d_k)={rho_perp:.2f}")
    plt.tight_layout()
    fig.savefig(HERE / "figures/H_shift_covariance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    print(f"\nVERDICT (v1, raw incl. softmax-invariant mode): {verdict}")
    print(f"VERDICT (v2, softmax-relevant residual):        {verdict_v2}")
    print("wrote shift_covariance.npz + summary + figure to", HERE)


if __name__ == "__main__":
    main()

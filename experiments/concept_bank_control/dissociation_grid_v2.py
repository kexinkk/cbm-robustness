"""Accuracy-recovery vs explanation-recovery, v2 (thesis 7.6 metric revision).

Changes vs dissociation_grid.py (author decisions 2026-09-09):
  1. POPULATION: one fixed set for every adapter — the clean-correct images
     (the interpretability the model promised). Kills the per-adapter selection
     artifact of scoring each method only on the images it happens to fix.
     The v1 recovered-set numbers are kept as a secondary block.
  2. STABILITY: primary = clean-mass retention — the share of the clean
     explanation's top-K phi mass still cited under the adapter,
     retention_i = sum_{k in topK_clean_i ∩ topK_a_i} phihat_clean_i,k
     (phihat = clamped clean phi over top-K, normalized to 1). Asymmetric by
     design: newly cited concepts are not penalized here — GROUNDING judges
     whatever is cited now. Hard top-5 Jaccard kept as secondary (v1 continuity).
  3. SCALE: full 50k per cell from `imagenet_c_propagation` caches (v1: n=1000).
  4. ADAPTERS: b0 (the damage floor), s3_v1 (LPR), cr_s2_v1 (CR),
     s2s3_v1 (CR+LPR), conda_lpa. CSA dropped (not discussed in 7.6).
  5. Emits per-cell b0 concept-flux histograms (entered/exited concept ids vs
     clean) for a later d_k join — appendix panel, not chapter-critical.

phi_{c,k} = W_{c,k} * scaler(a)_k for the TRUE class; explanation = top-5 phi.
CPU-only, forward-only from saved artifacts; no CLIP image pass (class-text
embeddings computed once on CPU and cached).

Modes: --cell-index N / SHARD_ID env (one cell) | --aggregate.
Restartable: existing per-cell jsons are skipped.

CR-only re-score (2026-09-29, CR ridge solver switch): `--only-cr` recomputes
just the adapters whose forward uses the CR W_r (cr_s2_v1, s2s3_v1) plus b0
(sanity: must equal the stored b0 row exactly) and merges them into the
existing per-cell json; every other adapter row is carried over untouched.
Logged under `rescore_log`; a cell already carrying the tag is skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from datasets.paths import CHECKPOINT_DIR  # noqa: E402
from cbm.dcbm.persistence import load_cbm_artifacts  # noqa: E402
from recovery.eval_grid import recovery_provenance  # noqa: E402
from cbm.dcbm.pipeline import (  # noqa: E402
    _read_upstream_emb, _resolve_dcbm_repo, _UPSTREAM_DATASET_NAME, _DEFAULT_MODEL_TAG,
)

DS = "imagenet"  # cifar10 pending cache enrichment (job 6844003)
KT = 5
PHA = REPO / "experiments" / "post_hoc_adaptation"
PROP = REPO / "experiments" / "imagenet_c_propagation"
OUT = HERE / DS / "dissociation_v2"
RESULTS = OUT / "results"

# Extension 2026-09-11: restd_a/b, dk800 (deployed retrain), CSA arms.
PAIR_TRAIN = REPO / "data" / "post_hoc_adaptation" / "imagenet" / "train"
DK_CKPT = (REPO / "experiments" / "imagenet_pruned_bank_deployed_retrain"
           / "runs" / "dk400_seed0.pt")   # dk400 (author call 2026-09-11; was dk800)
TRAIN_SEVS = {1, 3, 5}          # corrupted-train cache coverage (restd_b)
RESTD_RC = dict(epochs=8, lr=1e-4, batch_size=2048, l2_reg=1e-4, seed=0)
# restd_b uses seed 0 only here: accuracy seed spread was ±0.0001 (summary.json)

FAMILIES = ["motion_blur", "gaussian_noise", "jpeg_compression", "fog",
            "random_pixel_dropout", "salt_and_pepper", "sparse_random_occlusion",
            "patch_masking", "row_column_dropout", "structured_pixel_dropout"]
OCCLUSION = {"sparse_random_occlusion", "patch_masking", "row_column_dropout",
             "structured_pixel_dropout"}
SEVS = [1, 2, 3, 4, 5]


def build_cells():
    return [("clean", 0)] + [(f, s) for f in FAMILIES for s in SEVS]


def cell_tag(c, s):
    return f"{c}_s{s}"


def Wb(state_or_module):
    if hasattr(state_or_module, "linear"):
        return state_or_module.linear.weight.detach().float(), state_or_module.linear.bias.detach().float()
    sd = state_or_module
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    wk = "linear.weight" if "linear.weight" in sd else "weight"
    bk = "linear.bias" if "linear.bias" in sd else "bias"
    return sd[wk].float(), sd[bk].float()


def topphi(X, W, b, y):
    """(preds, top-K phi indices, top-K phi values) for the true class y."""
    logits = X @ W.t() + b
    phi = W[y] * X
    vals, idx = phi.topk(KT, 1)
    return logits.argmax(1), idx, vals


def jac5(A, B):
    """Hard top-5 Jaccard per row (v1 continuity metric)."""
    inter = (A.unsqueeze(2) == B.unsqueeze(1)).any(2).sum(1).float()
    return (inter / (2 * KT - inter)).numpy()


def retention(E_clean, V_clean, E_a):
    """Clean-mass retention per row; rows with no positive clean mass -> nan."""
    w = V_clean.clamp(min=0)
    denom = w.sum(1)
    hit = (E_clean.unsqueeze(2) == E_a.unsqueeze(1)).any(2)      # (N,KT) clean-k cited by adapter
    kept = (w * hit).sum(1)
    out = (kept / denom).numpy()
    out[denom.numpy() <= 0] = np.nan
    return out


def fwd(X, W, b, y):
    """topphi + the full per-image phi over the head's basis. phi = W[y]*X (N,Kb).

    (pred, E, V) are bit-identical to topphi; phi is the extra return used only by
    the value-fidelity metrics (cosine / Spearman of contributions)."""
    logits = X @ W.t() + b
    phi = W[y] * X
    vals, idx = phi.topk(KT, 1)
    return logits.argmax(1), idx, vals, phi


def _ordinal_rank(x):
    """0-based ordinal ranks per row via one argsort + scatter (half the cost of a
    double argsort). Ties broken by position; phi ties are effectively never exact."""
    order = x.argsort(1)
    ranks = torch.empty_like(x)
    pos = torch.arange(x.shape[1], dtype=x.dtype).expand_as(x)
    ranks.scatter_(1, order, pos)
    return ranks


def phi_full_fidelity(phi_ref, phi_test):
    """Per-image cosine and Spearman of the FULL phi contribution vector.

    Support = the whole head basis (2048 concepts; 400 for the pruned dk bank, its
    own kept space -- both forwards share it). Cosine measures magnitude fidelity of
    the entire contribution profile, Spearman its rank fidelity -- the reweighting
    that hard top-K set retention cannot see. Self-referenced by the caller
    (phi_ref = adapter clean, phi_test = adapter corrupted). Returns (cos, spear)
    numpy arrays (N,)."""
    cos = ((phi_ref * phi_test).sum(1)
           / (phi_ref.norm(dim=1) * phi_test.norm(dim=1)).clamp_min(1e-12)).numpy()
    rr = _ordinal_rank(phi_ref)
    tt = _ordinal_rank(phi_test)
    rr = rr - rr.mean(1, keepdim=True)
    tt = tt - tt.mean(1, keepdim=True)
    spear = ((rr * tt).sum(1)
             / (rr.norm(dim=1) * tt.norm(dim=1)).clamp_min(1e-12)).numpy()
    return cos, spear


def class_text_matrix(bank, device="cpu"):
    """(K, C) cos(concept, class text); cached to OUT/class_text_G.pt."""
    p = OUT / "class_text_G.pt"
    if p.exists():
        return torch.load(p, map_location="cpu")
    tp = (_resolve_dcbm_repo(None) / "data" / "Embeddings"
          / f"images_{_UPSTREAM_DATASET_NAME[DS]}_test_{_DEFAULT_MODEL_TAG}.torch")
    _, _, names = _read_upstream_emb(tp)
    from grounding_pilot import class_text_embeddings
    T = class_text_embeddings(sorted(set(names)), DS, device).cpu().float()
    G = F.normalize(bank, dim=-1) @ T.t()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".tmp.{os.getpid()}")
    torch.save(G, tmp)
    tmp.replace(p)
    return G


def load_cell_acts(corruption, severity, *, with_emb=False):
    """(concept_acts (N,K) f32, labels (N,), image_ids[, clip_emb]) from monolithic caches."""
    if corruption == "clean":
        base = CHECKPOINT_DIR / f"{DS}_baseline" / "clean_propagation"
        out = (torch.load(base / "concept_act.pt", map_location="cpu").float(),
               torch.load(base / "labels.pt", map_location="cpu").long(),
               list(torch.load(base / "image_ids.pt", map_location="cpu")))
        if with_emb:
            out = out + (torch.load(base / "clip_emb.pt", map_location="cpu").float(),)
        return out
    tag = cell_tag(corruption, severity)
    blob = torch.load(PROP / tag / "per_image" / f"{tag}.pt", map_location="cpu")
    out = (blob["concept_acts"].float(), blob["labels"].long(), list(blob["image_ids"]))
    if with_emb:
        out = out + (blob["clip_emb"].float(),)
    return out


def load_train_pool(corruption, severity):
    """Corrupted-train pool for restd_b: (X (M,K) f32, y (M,) long).

    Same convention as run_restandardization.py: labels joined from the
    clean-train cache by image_id (corrupted cells store no y)."""
    clean = torch.load(PAIR_TRAIN / "clean.cached.pt", map_location="cpu", weights_only=False)
    if corruption == "clean":
        return clean["X"].float(), clean["y"].long()
    y_by_id = dict(zip(clean["image_ids"], clean["y"].tolist()))
    blob = torch.load(PAIR_TRAIN / f"{corruption}_sev{severity}.cached.pt",
                      map_location="cpu", weights_only=False)
    keep = [i for i, iid in enumerate(blob["image_ids"]) if iid in y_by_id]
    X = blob["X"][keep].float()
    y = torch.tensor([y_by_id[blob["image_ids"][i]] for i in keep], dtype=torch.long)
    return X, y


CR_ADAPTERS = ("cr_s2_v1", "s2s3_v1")


def process_cell(corruption, severity, only=None):
    # `only`: optional adapter-name set to compute (b0 always runs: the
    # recovered-set block and the concept flux reference it). None = all.
    def want(name):
        return only is None or name == "b0" or name in only

    art = load_cbm_artifacts(CHECKPOINT_DIR / f"{DS}_baseline", device="cpu")
    bank, scaler = art["centroids"].float(), art["scaler"]
    Wc, bc = Wb(art["linear_head"])
    Wv1, bv1 = Wb(torch.load(PHA / "v1" / DS / "sev3" / "head.pt",
                             map_location="cpu", weights_only=False))
    W_r = torch.load(PHA / "recovery" / DS / "single" / "W_r.pt",
                     map_location="cpu")["W_r"].float()
    G = class_text_matrix(bank)                       # (K, C)
    chance_by_class = G.mean(0)                       # (C,) bank floor per class

    # Clean reference (fixed population + promised explanation).
    # v3 (2026-09-11): keep clean acts/emb — every adapter also runs a clean-input
    # forward, giving the adapt_cost / corr_stability decomposition.
    a_clean, y, ids_clean, ce_clean = load_cell_acts("clean", 0, with_emb=True)
    Xclean = torch.from_numpy(scaler.transform(a_clean.numpy())).float()
    pred_clean, E_clean, V_clean = topphi(Xclean, Wc, bc, y)
    clean_ok = (pred_clean == y).numpy()

    a_corr, y_cell, ids_cell, ce = load_cell_acts(corruption, severity, with_emb=True)
    assert ids_cell == ids_clean, f"image order mismatch in {cell_tag(corruption, severity)}"
    assert torch.equal(y_cell, y)
    Xc = torch.from_numpy(scaler.transform(a_corr.numpy())).float()

    def grounding(E):
        g = G[E, y.unsqueeze(1)].mean(1).numpy()      # (N,) mean cos of cited concepts
        return g - chance_by_class[y].numpy()         # lift over bank floor

    # v3: every adapter = (corrupted-input triple, clean-input triple); the clean
    # forward uses the SAME per-cell transform/head, giving self-referenced
    # corruption stability + adaptation cost. triple = (pred, E, V).
    stock_clean = (pred_clean, E_clean, V_clean)
    adapters, fid = {}, {}
    ones = np.ones(int(len(y)), dtype=np.float32)      # reset-on-clean fidelity placeholder

    def _add(name, Xc_, Xcl_, W, b):
        """Store (corrupted triple, clean triple) + self-referenced phi fidelity
        (clean phi vs corrupted phi). Full phi is freed on return."""
        if not want(name):
            return
        pc = fwd(Xc_, W, b, y)                          # corrupted forward
        pcl = fwd(Xcl_, W, b, y)                        # clean forward, same head/transform
        adapters[name] = (pc[:3], pcl[:3])
        fid[name] = phi_full_fidelity(pcl[3], pc[3])

    _add("b0", Xc, Xclean, Wc, bc)
    _add("s3_v1", Xc, Xclean, Wv1, bv1)
    X_cr = torch.from_numpy(scaler.transform((a_corr @ W_r).numpy())).float()
    X_cr_cl = torch.from_numpy(scaler.transform((a_clean @ W_r).numpy())).float()
    _add("cr_s2_v1", X_cr, X_cr_cl, Wc, bc)
    _add("s2s3_v1", X_cr, X_cr_cl, Wv1, bv1)
    if not want("conda_lpa"):
        pass
    elif corruption == "clean":
        adapters["conda_lpa"] = (stock_clean, stock_clean)   # LPA resets to B0 on clean
        fid["conda_lpa"] = (ones, ones)
    else:
        lpa_p = PHA / "conda" / DS / "lpa" / f"{corruption}_sev{severity}" / "head.pt"
        if lpa_p.exists():
            Wl, bl = Wb(torch.load(lpa_p, map_location="cpu", weights_only=False))
            _add("conda_lpa", Xc, Xclean, Wl, bl)
    del X_cr, X_cr_cl

    # --- restd_a/b (per-cell scaler; clean forward through the same scaler) --
    new_scaler = StandardScaler().fit(a_corr.numpy())
    X_rs = torch.from_numpy(new_scaler.transform(a_corr.numpy())).float()
    X_rs_cl = torch.from_numpy(new_scaler.transform(a_clean.numpy())).float()
    _add("restd_a", X_rs, X_rs_cl, Wc, bc)

    # restd_b: head refit on corrupted-train (seed 0; accuracy seed spread was
    # ±0.0001). Matched cells only (train cache sev 1/3/5).
    if want("restd_b") and (corruption == "clean" or severity in TRAIN_SEVS):
        from recovery.retrain.pooled import retrain_short_sgd
        Xtr, ytr = load_train_pool(corruption, severity)
        Xtr_std = torch.from_numpy(new_scaler.transform(Xtr.numpy())).float()
        head_b = retrain_short_sgd(Xtr_std, ytr, num_classes=int(Wc.shape[0]),
                                   warm_init=art["linear_head"], device="cpu", **RESTD_RC)
        Wb_, bb_ = Wb(head_b)
        _add("restd_b", X_rs, X_rs_cl, Wb_, bb_)
        del Xtr, Xtr_std
    del X_rs, X_rs_cl

    # Pre-softmax bank logits (corrupted + clean), shared by dk400 + CSA arms.
    norms_sq_t = (bank ** 2).sum(dim=1, keepdim=True).t()
    raw = (ce @ bank.t()) / norms_sq_t
    raw_cl = (ce_clean @ bank.t()) / norms_sq_t

    # dk400: deployed-retrain pruned bank. The deployed pruned pipeline computes
    # softmax over the KEPT concepts (bank injected as clustered_concepts), NOT
    # a slice of the full-2048 softmax — its scaler was fit on that basis.
    # phi indices mapped back to original concept ids for one-space retention.
    if want("dk400"):
        dk = torch.load(DK_CKPT, map_location="cpu", weights_only=False)
        keep = torch.from_numpy(np.asarray(dk["keep_ids"], dtype=np.int64))
        Wd, bd = Wb(dk["head_state"])

        def _dk_full(rw):
            a_dk = F.softmax(rw[:, keep], dim=1)
            X_dk = torch.from_numpy(dk["scaler"].transform(a_dk.numpy())).float()
            return fwd(X_dk, Wd, bd, y)                     # 400-dim kept-space forward

        pc_dk, pcl_dk = _dk_full(raw), _dk_full(raw_cl)
        adapters["dk400"] = ((pc_dk[0], keep[pc_dk[1]], pc_dk[2]),
                             (pcl_dk[0], keep[pcl_dk[1]], pcl_dk[2]))
        fid["dk400"] = phi_full_fidelity(pcl_dk[3], pc_dk[3])   # over the kept 400-dim basis
        del pc_dk, pcl_dk

    for arm in ("conda_csa", "conda_csa_lpa"):
        if not want(arm):
            continue
        if corruption == "clean":
            adapters[arm] = (stock_clean, stock_clean)     # proj/head reset on clean
            fid[arm] = (ones, ones)
            continue
        cdir = PHA / "conda" / DS / arm.replace("conda_", "") / f"{corruption}_sev{severity}"
        projw = torch.load(cdir / "proj.pt", map_location="cpu")["weight"].float()
        if arm.endswith("lpa"):
            Wx, bx = Wb(torch.load(cdir / "head.pt", map_location="cpu", weights_only=False))
        else:
            Wx, bx = Wc, bc

        def _csa_full(rw):
            a_csa = F.softmax(rw @ projw.t(), dim=1)
            X_csa = torch.from_numpy(scaler.transform(a_csa.numpy())).float()
            return fwd(X_csa, Wx, bx, y)                # 2048 basis, same as stock

        pc_c, pcl_c = _csa_full(raw), _csa_full(raw_cl)
        adapters[arm] = (pc_c[:3], pcl_c[:3])
        fid[arm] = phi_full_fidelity(pcl_c[3], pc_c[3])
        del pc_c, pcl_c
    del raw, raw_cl, ce, ce_clean, a_corr, a_clean, Xclean

    pred_b0, E_b0, _ = adapters["b0"][0]
    fam = ("clean" if corruption == "clean"
           else "occlusion" if corruption in OCCLUSION else "photometric")
    ok = clean_ok
    rows = []
    for name, ((pred_a, E_a, _va), (pred_ac, E_ac, V_ac)) in adapters.items():
        ret = retention(E_clean, V_clean, E_a)        # v2 fused number (kept for continuity)
        cost = retention(E_clean, V_clean, E_ac)      # adaptation cost: clean-input drift vs promise
        stab = retention(E_ac, V_ac, E_a)             # corruption stability: self-referenced
        j5 = jac5(E_clean, E_a)                        # fused set overlap: stock clean vs adapter corr
        j_cost = jac5(E_clean, E_ac)                  # cost set overlap: stock clean vs adapter clean
        j_stab = jac5(E_ac, E_a)                      # stability set overlap: adapter clean vs adapter corr
        pcos, pspear = fid[name]                       # full-phi cosine / Spearman, self-referenced
        g_a = grounding(E_a)
        rec = ok & (pred_b0 != y).numpy() & (pred_a == y).numpy()
        row = {
            "dataset": DS, "adapter": name, "corruption": corruption,
            "family": fam, "severity": severity,
            "n_pop": int(ok.sum()),
            "acc_pop": round(float((pred_a == y).numpy()[ok].mean()), 4),
            "stability_retention": round(float(np.nanmean(ret[ok])), 4),
            "adapt_cost": round(float(np.nanmean(cost[ok])), 4),
            "corr_stability": round(float(np.nanmean(stab[ok])), 4),
            "jaccard5": round(float(j5[ok].mean()), 4),
            "jac_cost": round(float(j_cost[ok].mean()), 4),
            "jac_stab": round(float(j_stab[ok].mean()), 4),
            "phi_cos_stab": round(float(np.nanmean(pcos[ok])), 4),
            "phi_spearman_stab": round(float(np.nanmean(pspear[ok])), 4),
            "ground_lift": round(float(g_a[ok].mean()), 4),
            # secondary: v1-style recovered-set block (n/a for b0 by construction)
            "n_recovered": int(rec.sum()),
            "retention_recovered": round(float(np.nanmean(ret[rec])), 4) if rec.sum() else None,
            "jaccard5_recovered": round(float(j5[rec].mean()), 4) if rec.sum() else None,
        }
        rows.append(row)

    # b0 concept flux vs clean (entered/exited ids) over the fixed population —
    # sparse histograms for the later d_k join (appendix panel).
    hit = (E_clean.unsqueeze(2) == E_b0.unsqueeze(1)).any(2)     # clean-k still cited
    hit_b = (E_b0.unsqueeze(2) == E_clean.unsqueeze(1)).any(2)   # b0-k was in clean
    okt = torch.from_numpy(ok)
    exited = E_clean[okt][~hit[okt]]
    entered = E_b0[okt][~hit_b[okt]]
    K = bank.shape[0]
    flux = {
        "exited": {int(k): int(v) for k, v in
                   zip(*np.unique(exited.numpy(), return_counts=True))} if exited.numel() else {},
        "entered": {int(k): int(v) for k, v in
                    zip(*np.unique(entered.numpy(), return_counts=True))} if entered.numel() else {},
        "K": int(K),
    }
    return {"corruption": corruption, "severity": severity, "rows": rows,
            "b0_concept_flux": flux}


def aggregate():
    cells = build_cells()
    missing = [cell_tag(c, s) for c, s in cells
               if not (RESULTS / f"{cell_tag(c, s)}.json").exists()]
    if missing:
        raise SystemExit(f"aggregate: {len(missing)} missing, e.g. {missing[:5]}")
    rows = []
    for c, s in cells:
        rows += json.loads((RESULTS / f"{cell_tag(c, s)}.json").read_text())["rows"]
    out = {"dataset": DS, "K_top": KT, "population": "clean-correct (fixed for all adapters)",
           "metric_version": "v4 2026-09-15: v3 (adapt_cost x corr_stability weighted-retention "
                             "decomposition; stability_retention = fused; ground_lift reference-free) "
                             "+ unweighted set-overlap triple (jac_cost/jac_stab/jaccard5) motivating "
                             "the retention weighting, + full-phi value fidelity phi_cos_stab / "
                             "phi_spearman_stab (self-referenced clean-vs-corrupted contribution "
                             "vector over the whole 2048-dim head basis; 400-dim for dk400)",
           "rows": rows,
           "recovery_provenance": recovery_provenance(REPO / "experiments", DS),
           "rescore_tags": sorted({e["tag"] for c, s in cells for e in json.loads(
               (RESULTS / f"{cell_tag(c, s)}.json").read_text()).get("rescore_log", [])})}
    (HERE / DS / "dissociation_grid_v2.json").write_text(json.dumps(out, indent=1))

    import statistics as st
    print(f"=== {DS} v4 — fixed clean-correct population, full 50k ===")
    print(f"{'adapter':<12} {'acc':>7} {'cost':>7} {'stabil':>7} {'fused':>7} "
          f"{'jacC':>6} {'jacS':>6} {'jac5':>6} {'phiCos':>7} {'phiSpr':>7} {'g_lift':>8}   (50-cell corrupted mean)")
    for ad in ["b0", "s3_v1", "cr_s2_v1", "s2s3_v1", "conda_lpa",
               "restd_a", "restd_b", "dk400", "conda_csa", "conda_csa_lpa"]:
        sel = [r for r in rows if r["adapter"] == ad and r["severity"] > 0]
        if not sel:
            continue
        f = lambda k: st.mean(r[k] for r in sel if r.get(k) is not None)
        print(f"{ad:<12} {f('acc_pop'):>7.4f} {f('adapt_cost'):>7.4f} {f('corr_stability'):>7.4f} "
              f"{f('stability_retention'):>7.4f} {f('jac_cost'):>6.3f} {f('jac_stab'):>6.3f} "
              f"{f('jaccard5'):>6.3f} {f('phi_cos_stab'):>7.4f} {f('phi_spearman_stab'):>7.4f} "
              f"{f('ground_lift'):>8.4f}")


def rescore_cr(corruption, severity, outp, tag):
    """Recompute b0 + CR_ADAPTERS rows and merge into the existing cell json."""
    if not outp.exists():
        raise SystemExit(f"--only-cr needs an existing cell json: {outp}")
    old = json.loads(outp.read_text())
    if any(e.get("tag") == tag for e in old.get("rescore_log", [])):
        print(f"skip (rescored '{tag}'): {outp.name}")
        return
    t0 = time.time()
    res = process_cell(corruption, severity, only=set(CR_ADAPTERS))
    new_rows = {r["adapter"]: r for r in res["rows"]}
    old_rows = {r["adapter"]: r for r in old["rows"]}
    b0_identical = new_rows["b0"] == old_rows["b0"]
    flux_identical = json.loads(json.dumps(res["b0_concept_flux"])) == old["b0_concept_flux"]
    if not b0_identical:
        print(f"  !! SANITY: b0 row differs\n    old {old_rows['b0']}\n    new {new_rows['b0']}")
    changes = {}
    for ad in CR_ADAPTERS:
        o, n = old_rows.get(ad), new_rows[ad]
        changes[ad] = {k: [o.get(k) if o else None, n[k]] for k in
                       ("acc_pop", "adapt_cost", "corr_stability", "stability_retention")}
    old["rows"] = [new_rows[r["adapter"]] if r["adapter"] in CR_ADAPTERS else r
                   for r in old["rows"]]
    old.setdefault("rescore_log", []).append({
        "tag": tag, "adapters": list(CR_ADAPTERS),
        "b0_row_identical": b0_identical, "b0_flux_identical": flux_identical,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "wall_seconds": round(time.time() - t0, 1), "old_vs_new": changes,
    })
    tmp = outp.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(old, indent=1))
    tmp.replace(outp)
    print(f"[rescore-cr] {outp.name} b0_identical={b0_identical} flux_identical={flux_identical} "
          f"({round(time.time() - t0, 1)}s)")
    for ad, ch in changes.items():
        print(f"  {ad:<10} " + "  ".join(f"{k}={v[0]}->{v[1]}" for k, v in ch.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-index", type=int, default=None)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--only-cr", action="store_true",
                    help="recompute b0 + CR adapters only and merge into the existing cell json")
    ap.add_argument("--rescore-tag", default="cr_relative_f64_20260929")
    args = ap.parse_args()
    if args.aggregate:
        aggregate()
        return
    idx = args.cell_index if args.cell_index is not None else int(os.environ.get("SHARD_ID", -1))
    cells = build_cells()
    if not 0 <= idx < len(cells):
        raise SystemExit(f"cell index {idx} out of range 0..{len(cells) - 1}")
    corruption, severity = cells[idx]
    RESULTS.mkdir(parents=True, exist_ok=True)
    outp = RESULTS / f"{cell_tag(corruption, severity)}.json"
    if args.only_cr:
        rescore_cr(corruption, severity, outp, args.rescore_tag)
        return
    if outp.exists():
        print(f"skip (exists): {outp.name}")
        return
    t0 = time.time()
    print(f"[cell {idx}] {cell_tag(corruption, severity)}")
    res = process_cell(corruption, severity)
    res["wall_seconds"] = round(time.time() - t0, 1)
    outp.write_text(json.dumps(res, indent=1))
    for r in res["rows"]:
        print(f"  {r['adapter']:<12} acc={r['acc_pop']:.4f} ret={r['stability_retention']:.4f} "
              f"jac5={r['jaccard5']:.4f} g={r['ground_lift']:+.4f}")


if __name__ == "__main__":
    main()

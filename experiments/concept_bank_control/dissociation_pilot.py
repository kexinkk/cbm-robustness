"""Accuracy-recovery vs interpretability-recovery dissociation.

Phase-5's S3-V1 head-retrain restores accuracy under corruption. Question: on the
images it FIXES (B0 wrong under corruption → adapted correct), does the *explanation*
return to the clean one, or does the model become "right for different/ungrounded
reasons"?

Frozen bank + frozen scaler throughout; only the head changes (clean head vs S3-V1
adapted head, `v1/<ds>/sev3/head.pt`). Contribution φ_{c,k}=W_{c,k}·scaler(a)_k for
the TRUE class (comparable across heads). Top-5 sets:
  E_clean  = top-φ(clean emb,  clean head)
  E_b0     = top-φ(corrupt emb, clean head)     ← the damage
  E_adapt  = top-φ(corrupt emb, adapted head)   ← the "repair"
On the recovered set:
  explanation-recovery = Jaccard(E_clean, E_adapt)   high ⇒ same reasons; low ⇒ different
  damage               = Jaccard(E_clean, E_b0)
  grounding(E_adapt) vs grounding(E_clean) to true-class text  ⇒ still grounded?

Usage: python dissociation_pilot.py --dataset {cifar10,imagenet}
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src")); sys.path.insert(0, str(HERE))

from datasets.paths import CHECKPOINT_DIR
from cbm.dcbm.persistence import load_cbm_artifacts
from cbm.dcbm.pipeline import (_read_upstream_emb, _resolve_dcbm_repo,
                                      _UPSTREAM_DATASET_NAME, _DEFAULT_MODEL_TAG as _UPSTREAM_MODEL_TAG)
from recovery.eval_grid import (load_test_subset, _swap_head,
                                                           _load_head_state)
from cbm.dcbm.bank_control.fit_and_eval import bank_activations
from grounding_pilot import class_text_embeddings

CELLS = [("gaussian_noise", 5), ("patch_masking", 5)]
TEST_SUBSET = {"cifar10": dict(n_per_class=100, n_classes=10),
               "imagenet": dict(n_per_class=1, n_classes=1000)}
KT = 5
V1 = REPO_ROOT / "experiments" / "post_hoc_adaptation" / "v1"


def phi_top(emb, bank, scaler, head, ref_class):
    a = bank_activations(emb, bank)
    X = torch.from_numpy(scaler.transform(a.numpy())).float()
    pred = head(X).argmax(1)
    phi = head.linear.weight.detach()[ref_class] * X        # (N,K) φ for the reference (true) class
    return phi.topk(KT, 1).indices, pred, phi


def jac(A, B):
    return np.array([len(set(a.tolist()) & set(b.tolist())) / len(set(a.tolist()) | set(b.tolist()))
                     for a, b in zip(A, B)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cifar10", "imagenet"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(); ds = a.dataset
    art = load_cbm_artifacts(CHECKPOINT_DIR / f"{ds}_baseline", device="cpu")
    bank, scaler, head_clean = art["centroids"].float(), art["scaler"], art["linear_head"].eval()
    adapt = _swap_head(dict(art), _load_head_state(V1 / ds / "sev3" / "head.pt"), device="cpu")
    head_adapt = adapt["linear_head"].eval()

    tp = _resolve_dcbm_repo(None) / "data" / "Embeddings" / f"images_{_UPSTREAM_DATASET_NAME[ds]}_test_{_UPSTREAM_MODEL_TAG}.torch"
    _, _, names = _read_upstream_emb(tp); sorted_classes = sorted(set(names))
    subset = load_test_subset(ds, art, device="cpu", **TEST_SUBSET[ds])
    y = subset.labels
    T = class_text_embeddings(sorted_classes, ds, a.device)
    G_kc = F.normalize(bank, dim=-1) @ T.t()                  # (K,C) concept↔class-text cosine
    cache = REPO_ROOT / "data" / "post_hoc_adaptation" / "test_clip_emb" / ds

    out = {"dataset": ds, "results": []}
    for corr, sev in CELLS:
        ce = torch.load(cache / f"{corr}_sev{sev}.pt", map_location="cpu")["clip_emb"].float()
        E_clean, pred_clean, phi_clean = phi_top(subset.clean_clip_emb, bank, scaler, head_clean, y)
        E_b0,    pred_b0,    _         = phi_top(ce, bank, scaler, head_clean, y)
        E_adapt, pred_adapt, _         = phi_top(ce, bank, scaler, head_adapt, y)

        clean_ok = (pred_clean == y).numpy()
        b0_wrong = (pred_b0 != y).numpy()
        adapt_ok = (pred_adapt == y).numpy()
        recovered = clean_ok & b0_wrong & adapt_ok            # accuracy restored by adaptation
        R = recovered

        # grounding of cited concepts to TRUE class
        Gy = G_kc[:, y].t()                                   # (N,K)
        g_clean = Gy.gather(1, E_clean).mean(1).numpy()
        g_adapt = Gy.gather(1, E_adapt).mean(1).numpy()
        chance = Gy.mean(1).numpy()

        rec = {"corruption": corr, "n_recovered": int(R.sum()),
               "b0_corr_acc": round(float((pred_b0 == y)[torch.from_numpy(clean_ok)].float().mean()), 3),
               "adapt_corr_acc": round(float((pred_adapt == y)[torch.from_numpy(clean_ok)].float().mean()), 3),
               # on the recovered set: did the EXPLANATION come back to clean?
               "expl_recovery_jacc(clean,adapt)": round(float(jac(E_clean[R], E_adapt[R]).mean()), 3),
               "damage_jacc(clean,b0)": round(float(jac(E_clean[R], E_b0[R]).mean()), 3),
               # grounding lift on recovered set: clean vs adapted
               "ground_lift_clean": round(float((g_clean[R] - chance[R]).mean()), 3),
               "ground_lift_adapt": round(float((g_adapt[R] - chance[R]).mean()), 3)}
        out["results"].append(rec)
        print(f"  {corr:18s} | recovered={rec['n_recovered']:4d} "
              f"acc B0={rec['b0_corr_acc']:.2f}→adapt={rec['adapt_corr_acc']:.2f} || "
              f"EXPL recovery jac(clean,adapt)={rec['expl_recovery_jacc(clean,adapt)']:.3f} "
              f"vs damage jac(clean,b0)={rec['damage_jacc(clean,b0)']:.3f} || "
              f"GROUND lift clean={rec['ground_lift_clean']:+.3f} adapt={rec['ground_lift_adapt']:+.3f}",
              flush=True)

    outp = HERE / ds / "dissociation_pilot.json"
    outp.parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(outp, "w"), indent=1)
    print(f"\n=== {ds} DISSOCIATION READ ===", flush=True)
    for r in out["results"]:
        gap = r["expl_recovery_jacc(clean,adapt)"] - r["damage_jacc(clean,b0)"]
        verdict = ("explanation returns to clean" if gap > 0.10 else
                   "RIGHT ANSWER, DIFFERENT REASONS (expl stays ~damaged)")
        print(f"  {r['corruption']}: accuracy restored ({r['b0_corr_acc']}→{r['adapt_corr_acc']}); "
              f"expl-recovery {r['expl_recovery_jacc(clean,adapt)']:.3f} vs damage "
              f"{r['damage_jacc(clean,b0)']:.3f} (Δ={gap:+.3f}) → {verdict}", flush=True)
    print(f"[{ds}] -> {outp}", flush=True)


if __name__ == "__main__":
    main()

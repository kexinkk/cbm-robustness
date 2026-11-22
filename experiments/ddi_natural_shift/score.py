#!/usr/bin/env python
"""Score the deployed SkinCon models on DDI (natural shift), source-free only (2026-10-24, R3-4).

Per model: AUROC (logit difference, positive = class 0 = malignant) and balanced accuracy for
  stock          deployed model, clean-SkinCon standardizer
  restd          (mu, sigma) re-estimated on the whole DDI batch
  restd_tone     (mu, sigma) re-estimated on the images of one Fitzpatrick group only (per-tone rows)
overall and per Fitzpatrick group (12 / 34 / 56), plus ReStd from a 128-image batch resampled to a malignant
prevalence (label shift; the whole DDI set is scored). Reference: the same model on clean SkinCon test.
Output: <out>/scores.json; one CPU/GPU-light pass over cached features.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from exp_common import CFG, FEATS, OUT, REPO

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "post_hoc_adaptation_xfamily"))
import run_recovery_xfamily as X  # noqa: E402

FEATURE = {"dcbm": ("openai_z", "clip_emb"), "lfcbm": ("openai_z", "clip_emb"), "pcbm": ("openai_z", "clip_emb"),
           "lp": ("openai_z", "clip_emb"), "cfm": ("cfm", "cfm_max"), "laion_lp": ("cfm", "laion_z"),
           "slcbm": ("slcbm", "slcbm_h"), "salfcbm": ("salf_c", "salf_c")}


def metrics(pos, margin):
    return {"auc": float(roc_auc_score(pos, margin)), "bal_acc": float(balanced_accuracy_score(pos, margin > 0)),
            "n": int(len(pos)), "n_malignant": int(pos.sum())}


def main():
    import yaml
    xf = yaml.safe_load((REPO / "experiments" / "post_hoc_adaptation_xfamily" / "config.yaml").read_text())
    rng = np.random.default_rng(int(CFG["seed"]))
    out = {"dataset": "ddi", "models": {}, "label_shift_batch": CFG["label_shift"]["batch"], "git_sha": X._git_sha()}
    for fam in CFG["families"]:
        fc = xf["families"][fam]
        core = X.load_core(fc["module"])
        md = X._model_dir(fc, "skincon", fc["skincon"].get("model", ""))
        art = core.load_artifacts(md, device="cpu")
        f, key = FEATURE[fam]
        d = torch.load(FEATS / f"{f}.pt", weights_only=False)
        x = d[key].float()
        pos = np.array([c == "malignant" for c in d["classes"]])
        tone = np.array(d["skin_tone"])

        with torch.no_grad():
            raw = core.raw_acts_from_emb(x, art)

            def margin(a):
                lg = core.logits_from_std(a, art)
                return (lg[:, 0] - lg[:, 1]).numpy()

            def restd_from(idx):
                mu, sd = raw[idx].mean(0, keepdim=True), raw[idx].std(0, keepdim=True)
                return margin((raw - mu) / (sd + 1e-6))

            stock = margin(core.std_acts_from_emb(x, art))
            restd = restd_from(torch.arange(len(x)))
        r = {"model_dir": str(md.relative_to(REPO)), "stock": metrics(pos, stock), "restd": metrics(pos, restd),
             "per_tone": {}}
        for t in sorted(set(tone)):
            m = tone == t
            r["per_tone"][t] = {"stock": metrics(pos[m], stock[m]), "restd": metrics(pos[m], restd[m]),
                                "restd_tone": metrics(pos[m], restd_from(torch.as_tensor(np.flatnonzero(m)))[m])}
        P, N = np.flatnonzero(pos), np.flatnonzero(~pos)
        B = int(CFG["label_shift"]["batch"])
        ls = {}
        for p in [None] + list(CFG["label_shift"]["prevalence"]):
            vals = []
            for _ in range(int(CFG["label_shift"]["resamples"])):
                if p is None:
                    idx = rng.choice(len(x), B, replace=False)
                else:
                    k = int(round(p * B))
                    idx = np.concatenate([rng.choice(P, k, replace=False), rng.choice(N, B - k, replace=False)])
                vals.append(metrics(pos, restd_from(torch.as_tensor(idx))))
            ls["natural" if p is None else f"{p:.2f}"] = {k: float(np.mean([v[k] for v in vals])) for k in ("auc", "bal_acc")} | \
                {f"{k}_std": float(np.std([v[k] for v in vals])) for k in ("auc", "bal_acc")}
        r["label_shift"] = ls
        rec = json.loads((REPO / "experiments" / "post_hoc_adaptation_xfamily" / "recovery" / "skincon" / f"{fam}.json").read_text())
        r["skincon_clean_stock"] = {"auc": rec["clean_auc"]["b0"], "bal_acc": rec["clean_bal_acc"]["b0"]}
        out["models"][fam] = r
        print(f"{fam:9s} SkinCon clean {r['skincon_clean_stock']['auc']:.4f} | DDI stock {r['stock']['auc']:.4f} / "
              f"{r['stock']['bal_acc']:.4f}  ReStd {r['restd']['auc']:.4f} / {r['restd']['bal_acc']:.4f} | "
              + "  ".join(f"FST{t} {v['stock']['auc']:.3f}->{v['restd']['auc']:.3f}" for t, v in r["per_tone"].items()),
              flush=True)
    (OUT / "scores.json").write_text(json.dumps(out, indent=1))
    print(f"[done] {OUT / 'scores.json'}")


if __name__ == "__main__":
    main()

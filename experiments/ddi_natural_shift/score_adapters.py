#!/usr/bin/env python
"""Pre-deployment adapters of the SkinCon models on DDI (natural shift; 2026-10-25, follow-up to R3-4).

The adapters are fitted on SkinCon train with simulated corruptions only (sev 3, 10 corruptions; the RQ3
production fit, saved by `run_recovery_xfamily.py --mode fit`); nothing is fitted on DDI:
  cr            ridge map corrupted -> clean concept activations (no class labels), deployed head
  lpr           head refit on clean + corrupted SkinCon train
  cr_lpr        CR, then the head refit on CR-corrected activations
  restd_refit   ReStd (statistics from the DDI batch) + head refit on re-standardized corrupted train
stock / restd as in score.py. AUROC (logit difference, positive = malignant) + balanced accuracy, overall and
per Fitzpatrick group. Gate: every adapter reproduces its SkinCon clean AUROC from the RQ3 file (|d| <= 1e-3).
Output: <out>/scores_adapters.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from exp_common import CFG, FEATS, OUT, REPO
from score import FEATURE, metrics

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "post_hoc_adaptation_xfamily"))
import run_recovery_xfamily as X  # noqa: E402

XF = REPO / "experiments" / "post_hoc_adaptation_xfamily"
METHODS = ("stock", "restd", "cr", "lpr", "cr_lpr", "restd_refit")


def margins(core, art, ad, x):
    """{method: logit margin (class 0 - class 1)} on one batch x (ReStd statistics from x)."""
    with torch.no_grad():
        a = core.std_acts_from_emb(x, art)
        raw = core.raw_acts_from_emb(x, art)
        rs = (raw - raw.mean(0, keepdim=True)) / (raw.std(0, keepdim=True) + 1e-6)
        lin = lambda acts, wb: acts @ wb[0].t() + wb[1]
        lg = {"stock": core.logits_from_std(a, art), "restd": core.logits_from_std(rs, art),
              "cr": core.logits_from_std(a @ ad["W_r"], art), "lpr": lin(a, ad["lpr"]),
              "cr_lpr": lin(a @ ad["W_r"], ad["cr_lpr"]), "restd_refit": lin(rs, ad["restd_refit"])}
    return {m: (v[:, 0] - v[:, 1]).numpy() for m, v in lg.items()}


def main():
    import yaml
    xf = yaml.safe_load((XF / "config.yaml").read_text())
    out = {"dataset": "ddi", "fit": "SkinCon train, sev 3, 10 corruptions (RQ3 production fit)", "models": {},
           "git_sha": X._git_sha()}
    for fam in CFG["families"]:
        fc = xf["families"][fam]
        core = X.load_core(fc["module"])
        md = X._model_dir(fc, "skincon", fc["skincon"].get("model", ""))
        art = core.load_artifacts(md, device="cpu")
        ad = torch.load(XF / "recovery" / "skincon" / "adapters" / f"{fam}.pt", weights_only=False)
        assert ad["run_config"]["model_dir"] == str(md.relative_to(REPO)), (ad["run_config"]["model_dir"], md)

        # gate: SkinCon clean test reproduces the RQ3 clean AUROC of every adapter
        _, xs, ys, _ = core.load_emb_split(fc["skincon"].get("feat_ds", "skincon"), "test")
        ms = margins(core, art, ad, xs.float())
        rec = json.loads((XF / "recovery" / "skincon" / f"{fam}.json").read_text())["clean_auc"]
        gate = {}
        for m, key in zip(METHODS, ("b0", "restd", "cr", "lpr", "cr_lpr", "restd_refit")):
            gate[m] = metrics((ys == 0).numpy(), ms[m])["auc"] - rec[key]
            assert abs(gate[m]) <= 1e-3, (fam, m, gate[m])

        f, key = FEATURE[fam]
        d = torch.load(FEATS / f"{f}.pt", weights_only=False)
        x = d[key].float()
        pos = np.array([c == "malignant" for c in d["classes"]])
        tone = np.array(d["skin_tone"])
        md_ = margins(core, art, ad, x)
        r = {"model_dir": str(md.relative_to(REPO)), "gate_max_abs_d_auc": max(abs(v) for v in gate.values()),
             "skincon_clean": {m: rec[k] for m, k in zip(METHODS, ("b0", "restd", "cr", "lpr", "cr_lpr", "restd_refit"))},
             "ddi": {m: metrics(pos, v) for m, v in md_.items()}, "per_tone": {}}
        for t in sorted(set(tone)):
            m = tone == t
            r["per_tone"][t] = {meth: metrics(pos[m], v[m]) for meth, v in md_.items()}
        out["models"][fam] = r
        print(f"{fam:9s} gate {r['gate_max_abs_d_auc']:.1e} | DDI AUROC " +
              "  ".join(f"{m} {r['ddi'][m]['auc']:.3f}" for m in METHODS) +
              " | bACC " + "  ".join(f"{m} {r['ddi'][m]['bal_acc']:.3f}" for m in METHODS), flush=True)
    (OUT / "scores_adapters.json").write_text(json.dumps(out, indent=1))
    print(f"[done] {OUT / 'scores_adapters.json'}")


if __name__ == "__main__":
    main()

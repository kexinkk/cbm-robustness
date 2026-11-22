"""RQ1a confidence intervals and calibration from scores.npz (RQ1 R1-1 / R1-2; added 2026-10-24).

Per dataset and model (deployed families + LP / ZS references): clean and mean-corrupted score
(top-1, or AUROC of the logit margin for binary skin heads) with paired 95 % bootstrap CIs
(B = 1000 draws over test images, one draw shared by all models, rows aligned by image id);
drop and drop minus CLIP-LP (and LAION-LP, CFM's matched) drop with CIs; ECE (15 bins, max softmax) clean / sev 1 / 3 / 5,
stock and ReStd; mean confidence vs accuracy; binary heads: recall of class 0
(melanoma / malignant). Writes experiments/<ds>_failure_analysis/_shared/output_ci.json.
    python experiments/cub_failure_analysis/summarize_scores.py
"""
import glob, json, os
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

B = 1000


def auc(y, s):
    r = rankdata(s, axis=-1)
    pos = y.astype(bool)
    npos = pos.sum(-1); nneg = y.shape[-1] - npos
    return ((r * pos).sum(-1) - npos * (npos + 1) / 2) / (npos * nneg)


def ece(conf, correct, nb=15):
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, nb + 1)[:-1], np.linspace(0, 1, nb + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return e


res = {}
for ds in ["imagenet", "cub", "skincon", "derm7pt"]:
    files = sorted(glob.glob(f"experiments/{ds}_failure_analysis/*/scores.npz"))
    fams = [os.path.basename(os.path.dirname(f)) for f in files]
    D = {}
    ref_ids = None
    for fam, f in zip(fams, files):
        d = dict(np.load(f))
        ids = list(d["ids"])
        if ref_ids is None:
            ref_ids = ids
        pos = {i: k for k, i in enumerate(ids)}
        order = np.array([pos[i] for i in ref_ids])
        D[fam] = {k: (v[order] if (k != "meta" and v.ndim == 1 and len(v) == len(ids)) else v) for k, v in d.items()}
    n = len(ref_ids)
    binary = "margin_stock_clean" in D[fams[0]]
    cells = [k[len("pred_stock_"):] for k in D[fams[0]] if k.startswith("pred_stock_") and k != "pred_stock_clean"]
    idx = np.random.default_rng(0).integers(0, n, (B, n))
    out = {}
    for fam in fams:
        d = D[fam]; y = d["y"]
        if fam != fams[0] and binary:
            assert (y == D[fams[0]]["y"]).all(), f"{ds} {fam}: binary labels differ"
        if binary:
            cl = auc(y, d["margin_stock_clean"]); clb = auc(y[idx], d["margin_stock_clean"][idx])
            per = [auc(y, d[f"margin_stock_{c}"]) for c in cells]
            co = float(np.mean(per))
            cob = np.mean([auc(y[idx], d[f"margin_stock_{c}"][idx]) for c in cells], 0)
        else:
            c0 = (d["pred_stock_clean"] == y).astype(float)
            corr = np.stack([d[f"pred_stock_{c}"] == y for c in cells]).mean(0)
            cl, co = c0.mean(), corr.mean(); clb, cob = c0[idx].mean(1), corr[idx].mean(1)
        o = dict(clean=float(cl), corr=float(co), drop=float(cl - co),
                 clean_ci=np.percentile(clb, [2.5, 97.5]), corr_ci=np.percentile(cob, [2.5, 97.5]),
                 drop_ci=np.percentile(clb - cob, [2.5, 97.5]), _dropb=clb - cob,
                 ece_clean=ece(d["conf_stock_clean"], d["pred_stock_clean"] == y))
        for s in (1, 3, 5):
            cs = [c for c in cells if c.endswith(f"_s{s}")]
            o[f"ece_s{s}"] = float(np.mean([ece(d[f"conf_stock_{c}"], d[f"pred_stock_{c}"] == y) for c in cs]))
            o[f"ece_restd_s{s}"] = float(np.mean([ece(d[f"conf_restd_{c}"], d[f"pred_restd_{c}"] == y) for c in cs]))
            o[f"conf_s{s}"] = float(np.mean([d[f"conf_stock_{c}"].mean() for c in cs]))
            o[f"acc_s{s}"] = float(np.mean([(d[f"pred_stock_{c}"] == y).mean() for c in cs]))
        if binary:
            rec = lambda p: float((p[y == 0] == 0).mean())
            o["recall0_clean"] = rec(d["pred_stock_clean"])
            for s in (1, 3, 5):
                for arm in ("stock", "restd"):
                    o[f"recall0_{arm}_s{s}"] = float(np.mean([rec(d[f"pred_{arm}_{c}"]) for c in cells if c.endswith(f"_s{s}")]))
        o["conf_clean"] = float(d["conf_stock_clean"].mean())
        o["acc_clean"] = float((d["pred_stock_clean"] == y).mean())
        out[fam] = o
    for fam in fams:
        g = out[fam]["_dropb"] - out["lp"]["_dropb"]
        out[fam]["drop_vs_lp"] = out[fam]["drop"] - out["lp"]["drop"]
        out[fam]["drop_vs_lp_ci"] = np.percentile(g, [2.5, 97.5])
        g = out[fam]["_dropb"] - out["laion_lp"]["_dropb"]          # CFM's matched reference
        out[fam]["drop_vs_laion_lp"] = out[fam]["drop"] - out["laion_lp"]["drop"]
        out[fam]["drop_vs_laion_lp_ci"] = np.percentile(g, [2.5, 97.5])
    print(f"\n== {ds} ({'AUROC' if binary else 'top-1'}, n={n}, B={B})")
    for fam in fams:
        o = out[fam]
        print(f"{fam:9s} cl {o['clean']:.4f} [{o['clean_ci'][0]:.4f},{o['clean_ci'][1]:.4f}] "
              f"co {o['corr']:.4f} [{o['corr_ci'][0]:.4f},{o['corr_ci'][1]:.4f}] "
              f"drop {o['drop']:.4f} [{o['drop_ci'][0]:.4f},{o['drop_ci'][1]:.4f}] "
              f"dLP {o['drop_vs_lp']:+.4f} [{o['drop_vs_lp_ci'][0]:+.4f},{o['drop_vs_lp_ci'][1]:+.4f}] | "
              f"ECE {o['ece_clean']:.3f} {o['ece_s1']:.3f} {o['ece_s3']:.3f} {o['ece_s5']:.3f} rs5 {o['ece_restd_s5']:.3f} | "
              f"conf/acc cl {o['conf_clean']:.3f}/{o['acc_clean']:.3f} s5 {o['conf_s5']:.3f}/{o['acc_s5']:.3f}")
    summ = {f: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in o.items() if not k.startswith("_")}
            for f, o in out.items()}
    meta = {"metric": "auroc_margin" if binary else "top1", "n": n, "B": B, "seed": 0, "ref": "lp"}
    Path(f"experiments/{ds}_failure_analysis/_shared/output_ci.json").write_text(json.dumps({"meta": meta, "models": summ}, indent=1))
    res[ds] = {f: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in o.items() if not k.startswith("_")}
               for f, o in out.items()}

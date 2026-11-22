#!/usr/bin/env python
"""Derm7pt lesion occlusion of the six deployed CBMs (added 2026-11-15).

Test-time occlusion, no retraining: the deployed model (encoder -> CBL -> readout, frozen) scores the
Ch 6 clean frame (Resize(256)+CenterCrop(224), 395 test images) after the pixels inside / outside the
SAM2 pseudo-lesion mask (concept_localization/derm7pt/gt.pt, 310 kept) are replaced. Occlusion acts on
the uint8 224 frame, before the CLIP normalization, where the corruption enters in Ch 6.

Conditions: a full | b lesion black | c lesion skin-fill (mean colour outside the mask, same image) |
d lesion bounding box black | e skin black | f skin lesion-fill (mean colour inside the mask).
Per condition: AUROC melanoma vs rest from logit_0 - logit_1 (melanoma = class 0, isic_gate.py), bootstrap
95 % half-width (1000 resamples over images, seed 0, percentile interval / 2), balanced accuracy at argmax,
share of predictions changed vs (a), retained share (AUROC_x - 0.5)/(AUROC_a - 0.5), top-3 explanation
Jaccard vs (a) (contribution to the predicted class, margin row on the binary head, stable sort), top-1
change share. Gate: (a) on all 395 must match derm7pt_failure_analysis/<fam>/output.json clean AUROC to 0.005.

The model forwards are the Ch 6 map runners' (run_maps_{legrad,cfm,salfcbm,slcbm}.py); CFM and SL-CBM need
their own envs (see scripts/slurm/derm7pt_lesion_occlusion/occlusion.sbatch).

    python run_lesion_occlusion.py --family dcbm [--s3] [--smoke 40]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CL = REPO / "experiments" / "concept_localization"
sys.path[:0] = [str(REPO / "src"), str(CL)]
import exp_common as C  # noqa: E402  (numpy / torch / yaml only, importable in every env)

CFG = yaml.safe_load((HERE / "config.yaml").read_text())
DS = "derm7pt"
CONDS = CFG["conditions"]


# ---------------------------------------------------------------------------- model forwards (reused)
def scorer(fam: str, M: dict):
    """-> (fn(uint8 [b,224,224,3]) -> (standardized activations [b,K], logits [b,2]) on cuda, W_g [2,K], model_dir)."""
    if fam in ("dcbm", "lfcbm", "pcbm"):
        import run_maps_legrad  # noqa: F401  (same imports as the LeGrad map runner)
        from attribution.legrad_clip import LeGradCLIP, to_tensor
        from corruptions.corruption_eval import _load_clip
        from cbm.families import Family
        F_ = Family(DS, fam, device="cuda")
        assert str(F_.model_dir) == M["model_dir"][fam]
        lg = LeGradCLIP(_load_clip("cuda", "ViT-B/16")[0], start_layer=C.CFG["attribution"]["start_layer"])

        @torch.no_grad()
        def fn(xb):
            av = F_.core.std_acts_from_emb(lg.encode(to_tensor(xb, "cuda")), F_.art)
            return av.float(), F_.core.logits_from_std(av, F_.art).float()
        return fn, F_.art["W_g"].float(), str(F_.model_dir)
    if fam == "cfm":
        import run_maps_cfm as R
        from cbm.cfm.plan import load_cfg
        md = Path(M["model_dir"]["cfm"])
        art = tuple(torch.load(md / f"{n}.pt").float().cuda() for n in ("W_g", "b_g", "proj_mean", "proj_std"))
        m = R.CFMDense(load_cfg(REPO / "experiments" / "cfm_features" / "config.yaml")["cfm"], "cuda")

        def fn(xb):
            _, av, lo = R.acts_logits(m, xb, art)
            return av.float(), lo.float()
        return fn, art[0], str(md)
    if fam == "salfcbm":
        sys.path.insert(0, str(REPO / "experiments" / "cub_salfcbm"))
        import run_maps_salfcbm as R
        from run import Backbone   # SALF training script; module import only (as run_maps_salfcbm)
        md = Path(M["model_dir"]["salfcbm"])
        scfg = yaml.safe_load((REPO / "experiments" / "cub_salfcbm" / "config.yaml").read_text())
        g, pool = scfg["concepts"]["grid"], scfg["pooling"]
        W_g = torch.load(md / "W_g.pt").float()
        art = (torch.load(md / "W_c.pt").float().reshape(W_g.shape[1], -1).cuda(), W_g.cuda(),
               torch.load(md / "b_g.pt").float().reshape(-1).cuda(),
               torch.load(md / "proj_mean.pt").float().reshape(1, -1).cuda(),
               torch.load(md / "proj_std.pt").float().reshape(1, -1).cuda())
        bb = Backbone("clip_vitb16", g, "cuda", scfg["vit_cls"])

        def fn(xb):
            _, _, av, lo = R.forward(bb, xb, art, g, pool)
            return av.float(), lo.float()
        return fn, art[1], str(md)
    if fam == "slcbm":
        import run_maps_slcbm as R
        md = Path(M["model_dir"]["slcbm"])
        R.XF.set_dataset(DS, R.CONCEPT_SET[DS])
        deployed = yaml.safe_load((R.XF.EXP / "config.yaml").read_text())["deployed_seed"]
        assert md.name == f"model_seed{deployed}", md
        os.environ.setdefault("DCBM_CUB_DIR", "/nonexistent")       # load_model sets a CUB constant; unused here
        art = tuple(torch.load(md / f"{n}.pt").float().cuda() for n in ("W_g", "b_g", "proj_mean", "proj_std"))
        m = R.XF.load_model(deployed, "_paper")
        os.chdir(REPO)

        def fn(xb):
            _, _, av, lo = R.forward(m, xb, art)
            return av.float(), lo.float()
        return fn, art[0], str(md)
    raise ValueError(fam)


# ---------------------------------------------------------------------------- occlusion
def occlude(px: np.ndarray, mask: np.ndarray, cond: str) -> np.ndarray:
    """px uint8 [n,H,W,3], mask bool [n,H,W] (lesion) -> occluded uint8 copy."""
    x = np.array(px, dtype=np.uint8, copy=True)
    if cond == "a_full":
        return x
    for i in range(len(x)):
        m = mask[i]
        if cond == "b_lesion_black":
            x[i][m] = 0
        elif cond == "c_lesion_skinfill":
            x[i][m] = np.round(px[i][~m].reshape(-1, 3).astype(np.float64).mean(0)).astype(np.uint8)
        elif cond == "d_lesionbox_black":
            r, c = np.where(m.any(1))[0], np.where(m.any(0))[0]
            x[i, r.min():r.max() + 1, c.min():c.max() + 1] = 0
        elif cond == "e_skin_black":
            x[i][~m] = 0
        elif cond == "f_skin_lesionfill":
            x[i][~m] = np.round(px[i][m].reshape(-1, 3).astype(np.float64).mean(0)).astype(np.uint8)
        else:
            raise ValueError(cond)
    return x


# ---------------------------------------------------------------------------- metrics
def topk_stable(x: torch.Tensor, k: int) -> torch.Tensor:
    """concept_topk_stability/run.py rule: ties broken by concept index (stable descending sort)."""
    return torch.sort(x, dim=1, descending=True, stable=True).indices[:, :k]


def run_cond(fn, W, arr, B):
    los, tops = [], []
    for s in range(0, len(arr), B):
        av, lo = fn(np.ascontiguousarray(arr[s:s + B]))
        pr = lo.argmax(1)
        tops.append(topk_stable(C.class_weights(W, pr) * av, CFG["topk"]).cpu())
        los.append(lo.cpu())
    return torch.cat(los), torch.cat(tops)


def auroc(lo: torch.Tensor, y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y == 0, (lo[:, 0] - lo[:, 1]).numpy()))


def boot_halfwidth(lo, y, idx) -> float:
    from sklearn.metrics import roc_auc_score
    s, t = (lo[:, 0] - lo[:, 1]).numpy(), (y == 0)
    v = [roc_auc_score(t[b], s[b]) for b in idx if 0 < t[b].sum() < len(b)]
    return float((np.percentile(v, 97.5) - np.percentile(v, 2.5)) / 2)


def jaccard(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    out = []
    for r, q in zip(a.tolist(), b.tolist()):
        r, q = set(r), set(q)
        out.append(len(r & q) / len(r | q))
    return np.array(out)


def metrics(lo, top, y, idx, ref=None) -> dict:
    from sklearn.metrics import balanced_accuracy_score
    pred = lo.argmax(1)
    d = {"n": len(y), "n_melanoma": int((y == 0).sum()), "auroc": auroc(lo, y), "auroc_halfwidth": boot_halfwidth(lo, y, idx),
         "bacc": float(balanced_accuracy_score(y, pred.numpy())), "acc": float((pred.numpy() == y).mean())}
    if ref is not None:
        rlo, rtop = ref
        d["pred_change_share"] = float((pred != rlo.argmax(1)).float().mean())
        d["retained_share"] = (d["auroc"] - 0.5) / (auroc(rlo, y) - 0.5)
        d["expl_jaccard"] = float(jaccard(rtop, top).mean())
        d["top1_change_share"] = float((rtop[:, 0] != top[:, 0]).float().mean())
    return d


# ---------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=("dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"))
    ap.add_argument("--s3", action="store_true", help="also the ten corruptions at severity 3 (optional block of the spec)")
    ap.add_argument("--smoke", type=int, default=0, help="first n kept images only, no reference gate; writes results_smoke/")
    a = ap.parse_args()
    fam, t_start = a.family, time.time()
    torch.manual_seed(CFG["seed"]); np.random.seed(CFG["seed"])
    M = C.meta(DS)
    y_all = np.array(M["y"][fam])
    gt = torch.load(REPO / CFG["gt"], weights_only=False)
    assert gt["ids"] == M["ids"]
    ok = gt["ok"].numpy()
    mask_all = gt["obj_mask"].numpy()
    assert int(ok.sum()) == CFG["population"]["kept"]
    assert (gt["obj_mask"][gt["ok"]] == gt["obj_mask_raw"][gt["ok"]]).all()
    keep = np.where(ok)[0]
    if a.smoke:                                       # both classes: first n/2 melanoma + first n/2 other kept images
        keep = np.sort(np.concatenate([keep[y_all[keep] == 0][:a.smoke // 2], keep[y_all[keep] == 1][:a.smoke - a.smoke // 2]]))
    out_dir = HERE / ("results_smoke" if a.smoke else "results")
    out_dir.mkdir(exist_ok=True)
    px_dir = C.px_dir(DS)
    B = CFG["batch_images"]
    fn, W, model_dir = scorer(fam, M)
    W = W.cuda()
    rng = np.random.default_rng(CFG["bootstrap"]["seed"])
    res = {"family": fam, "model_dir": model_dir, "git_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
           capture_output=True, text=True).stdout.strip(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "conditions": CONDS, "topk": CFG["topk"], "population": "kept SAM2 masks (gt.pt ok)"}
    raw = {"ids_kept": [M["ids"][i] for i in keep]}

    # (a) on all 395 + reference gate
    t0 = time.time()
    clean = np.load(px_dir / "clean.npy", mmap_mode="r")
    sel395 = np.arange(len(y_all)) if not a.smoke else keep
    lo395, top395 = run_cond(fn, W, clean[sel395], B)
    ref_path = REPO / "experiments" / "derm7pt_failure_analysis" / fam / "output.json"
    ref = json.loads(ref_path.read_text())["cells"]["clean"]["auc"]
    a395 = auroc(lo395, y_all[sel395])
    idx395 = rng.integers(0, len(sel395), size=(CFG["bootstrap"]["n"], len(sel395)))
    res["check_a_395"] = {"n": int(len(sel395)), "auroc": a395, "auroc_halfwidth": boot_halfwidth(lo395, y_all[sel395], idx395),
                          "reference_auroc": ref, "reference_file": str(ref_path.relative_to(REPO)), "abs_diff": abs(a395 - ref),
                          "tolerance": CFG["gate_tolerance"]}
    mp = CL / DS / fam / "maps" / "clean.pt"          # Ch 6 direction-A clean pass of the same model: prediction agreement
    if mp.exists() and not a.smoke:
        res["check_a_395"]["pred_agreement_with_ch6_maps_clean"] = float((torch.load(mp, weights_only=False)["pred"] == lo395.argmax(1)).float().mean())
    print(f"[{fam}] (a) 395: AUROC {a395:.4f} vs reference {ref:.4f} (diff {abs(a395 - ref):.4f})", flush=True)
    raw["a_395"] = {"logits": lo395, "top": top395}
    if not a.smoke and abs(a395 - ref) > CFG["gate_tolerance"]:
        res["check_a_395"]["pass"] = False
        (out_dir / f"{fam}.json").write_text(json.dumps(res, indent=1))
        sys.exit(f"[{fam}] condition (a) AUROC {a395:.4f} differs from the reference {ref:.4f} by more than {CFG['gate_tolerance']}; stopping")
    res["check_a_395"]["pass"] = True if not a.smoke else None

    # clean frame, six conditions on the kept population
    y = y_all[keep]
    idx = rng.integers(0, len(keep), size=(CFG["bootstrap"]["n"], len(keep)))   # same resamples for every condition
    px, mk = np.asarray(clean[keep]), mask_all[keep]
    res["clean"], raw["clean"], refc = {}, {}, None
    for cond in CONDS:
        lo, top = run_cond(fn, W, occlude(px, mk, cond), B)
        refc = refc or (lo, top)
        res["clean"][cond] = metrics(lo, top, y, idx, None if cond == "a_full" else refc)
        raw["clean"][cond] = {"logits": lo, "top": top}
        print(f"[{fam}] clean {cond}: AUROC {res['clean'][cond]['auroc']:.3f}", flush=True)
    res["seconds_clean"] = time.time() - t0

    if a.s3:
        t1 = time.time()
        res["s3"], raw["s3"] = {}, {}
        for corr in CFG["corruptions_s3"]:
            arr = np.asarray(np.load(px_dir / f"{corr}_s3.npy", mmap_mode="r")[keep])
            res["s3"][corr], raw["s3"][corr], refc = {}, {}, None
            for cond in CONDS:
                lo, top = run_cond(fn, W, occlude(arr, mk, cond), B)
                refc = refc or (lo, top)
                res["s3"][corr][cond] = metrics(lo, top, y, idx, None if cond == "a_full" else refc)
                raw["s3"][corr][cond] = {"logits": lo, "top": top}
            print(f"[{fam}] s3 {corr}: " + " ".join(f"{c[0]}={res['s3'][corr][c]['auroc']:.3f}" for c in CONDS), flush=True)
        keys = ["auroc", "auroc_halfwidth", "bacc", "acc", "pred_change_share", "retained_share", "expl_jaccard", "top1_change_share"]
        res["s3_mean"] = {c: {k: float(np.mean([res["s3"][r][c][k] for r in CFG["corruptions_s3"]]))
                              for k in keys if k in res["s3"][CFG["corruptions_s3"][0]][c]} for c in CONDS}
        for c in CONDS:      # retained share of the CLEAN full-image AUROC, second reading of the s3 block
            res["s3_mean"][c]["retained_share_vs_clean_a"] = (res["s3_mean"][c]["auroc"] - 0.5) / (res["clean"]["a_full"]["auroc"] - 0.5)
        res["seconds_s3"] = time.time() - t1
    res["seconds_total"] = time.time() - t_start
    (out_dir / f"{fam}.json").write_text(json.dumps(res, indent=1))
    torch.save(raw, out_dir / f"{fam}_raw.pt")
    print(f"[{fam}] done in {res['seconds_total']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

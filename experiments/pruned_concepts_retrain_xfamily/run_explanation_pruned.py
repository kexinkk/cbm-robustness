#!/usr/bin/env python
"""E22: explanation loss of the pruned heads, CUB and ImageNet.

Version 1 (2026-11-07): CUB only, top-5.
Version 2 (2026-11-08, J3): --dataset imagenet (stored heads of the ImageNet retrain runs at the reported K),
  several top-k in one pass (--topk, prefixes of one stable sort), deployed reference recomputed at each k;
  CUB adds the smallest plateau K (LF-CBM 82, SALF-CBM 92). CUB outputs keep the version-1 names and format.
Version 2b (2026-11-10, J5): ImageNet K_min (smallest plateau size of tab:rq2:plateau_imn): DCBM 800, LF-CBM 1600,
  PCBM 3200, SALF-CBM 2048 (stored heads, same code path; deployed reference files reused).

Phase 1 (CUB retrain + save): run.py never saved the CUB DCBM / LF-CBM / PCBM pruned heads (only accuracies),
so this re-runs run.py::train_dcbm / train_saga with the recorded recipe, seed and keep_ids and saves
  data/pruned_concepts_retrain_xfamily/cub/<fam>/heads/<arm>_seed<s>.pt
  {"keep", "W", "b", "meta"} (SALF layout; W, b act on the standardized kept columns)
  + DCBM: "scaler_mean", "scaler_scale" (StandardScaler re-fit on the softmax over the K kept concepts)
  LF/PCBM: standardization = deployed proj_mean / proj_std restricted to keep (nothing new stored).
SALF-CBM heads come from run_feature.py's stored files (standardization = deployed, sliced).
ImageNet heads (no retrain here):
  DCBM     experiments/imagenet_pruned_bank_deployed_retrain/runs/<arm>_seed0.pt (keep_ids, head_state, sklearn scaler
           on the softmax over the kept centroids); recorded clean = eval_results.jsonl
  LF-CBM   data/pruned_family_retrain/lfcbm/<arm>_seed0.head.pt on imagenet_lfcbm_genericity/model (concept layer
           byte-identical to the deployed model_seed0); recorded clean = imagenet_pruned_concepts_family_retrain/runs/
  PCBM     data/pruned_family_retrain/pcbm_mmL/<arm>_seed0.head.pt on imagenet_pcbm_genericity/model_mmL (the August
           mmL concept set the retrain used; deployed reference = model_mmL_seed0, same concept list)
  SALF-CBM data/pruned_concepts_retrain_xfamily/imagenet/salfcbm/heads/<arm>_seed0.pt; recorded = results/imagenet/salfcbm/runs
A head is used only if its clean test accuracy is within TOL of the recorded run.

Phase 2 (metric): concept_topk_stability/run_explanation_detail.py on the pruned head (same explain() / jaccard /
topk_stable arithmetic). Population = test images the pruned head classifies correctly on clean input;
reference = the pruned head's own clean true-class top-k. Extra per cell, the overlap of the pruned head's shown
explanation D with the DEPLOYED model's clean true-class top-k A_dep (full ids):
  dep_share       |D ∩ A_dep| / k                       (as-is: share of the deployed top-k still shown)
  dep_jaccard     J(D, A_dep)                           (as-is)
  dep_share_renorm |D ∩ A_dep| / |A_dep ∩ keep|         (renormalized by what the kept set can show;
                                                         images with A_dep ∩ keep = ∅ excluded)
  dep_jaccard_restricted J(D, top-k of deployed φ^y among the kept concepts)
Same on clean (pruned clean true-class top-k vs A_dep) under "clean".
top-k for k < kmax are prefixes of the stable top-kmax (topk_stable = stable descending sort), so one pass serves all k.

    python run_explanation_pruned.py [--dataset cub|imagenet] [--only dcbm:dk256 ...] [--topk 1 3 5] [--force]
Output: results/<ds>/<fam>/explanation_detail_{K<K>,randK<K>}_seed0.json (CUB, top-5)
        results/<ds>/<fam>/explanation_detail_{K<K>,randK<K>}_seed0_top<k>.json (ImageNet, one file per k)
        results/imagenet/<fam>/explanation_detail_deployed_top<k>.json (deployed reference at k; k = 5 checked
        against concept_topk_stability/imagenet/<fam>_explanation_detail.json). CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TOPK_DIR = REPO / "experiments" / "concept_topk_stability"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(TOPK_DIR))                          # `run` = concept_topk_stability/run.py

import importlib  # noqa: E402
import importlib.util  # noqa: E402

import run as TS  # noqa: E402
import run_explanation_detail as RED  # noqa: E402
from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from cbm.families import Family  # noqa: E402
from loaders.paths import DATA_DIR  # noqa: E402
from common.seeding import set_all_seeds  # noqa: E402

_spec = importlib.util.spec_from_file_location("pruned_retrain_run", HERE / "run.py")
R = importlib.util.module_from_spec(_spec)                # pruned_concepts_retrain_xfamily/run.py
_spec.loader.exec_module(R)

assert TS.__file__.startswith(str(TOPK_DIR)), TS.__file__
jaccard, topk_stable, head_weights, _stats = TS.jaccard, TS.topk_stable, RED.head_weights, RED._stats

SEED, TOL = 0, 0.001
DS = "cub"                                                 # set by --dataset
MODELS = {
    # cub: E22 reported K (dcbm 256, lfcbm 247, pcbm 84, salfcbm 277), older K (dcbm 128 = smallest plateau, lfcbm 164)
    # and the smallest plateau size (J3, 2026-11-08: lfcbm 82, salfcbm 92; pcbm 84 and dcbm 128 already there)
    "cub": [("dcbm", 256), ("dcbm", 128), ("lfcbm", 164), ("lfcbm", 247), ("lfcbm", 82), ("pcbm", 84),
            ("salfcbm", 277), ("salfcbm", 92)],
    # imagenet: reported K of tab:rq2:plateau_imn (J3, 2026-11-08) + argmax-corrupted K* (J3 follow-up, 2026-11-08:
    # DCBM 1200, LF-CBM 3600; PCBM 4000 / SALF-CBM 3600 unchanged)
    # + K_min = smallest plateau size (J5, 2026-11-10: DCBM 800, LF-CBM 1600, PCBM 3200, SALF-CBM 2048)
    "imagenet": [("dcbm", 1600), ("dcbm", 1200), ("lfcbm", 4000), ("lfcbm", 3600), ("pcbm", 4000), ("salfcbm", 3600),
                 ("dcbm", 800), ("lfcbm", 1600), ("pcbm", 3200), ("salfcbm", 2048)],
}
TOPKS = {"cub": (5,), "imagenet": (1, 3, 5)}
CFG_T = yaml.safe_load((TOPK_DIR / "config.yaml").read_text())
EXP = REPO / "experiments"
IMN_FAMRET = {"lfcbm": ("lfcbm", "imagenet_lfcbm_genericity/model"),
              "pcbm": ("pcbm_mmL", "imagenet_pcbm_genericity/model_mmL")}
T0 = time.time()


def heads_dir(fam) -> Path:
    return DATA_DIR / "pruned_concepts_retrain_xfamily" / DS / fam / "heads"


def closure(fn) -> dict:
    return {n: c.cell_contents for n, c in zip(fn.__code__.co_freevars, fn.__closure__)}


# ------------------------------------------------------------------ phase 1 (CUB)
def retrain(F, fam, arm, data) -> Path:
    hp = heads_dir(fam) / f"{arm}_seed{SEED}.pt"
    if hp.exists():
        return hp
    rec_js = json.loads((R.out_dir(DS, fam) / "runs" / f"{arm}_seed{SEED}.json").read_text())
    keep = torch.as_tensor(rec_js["keep_ids"]).long()
    K_full = int(F.art["proj_mean"].shape[-1])
    if not arm.startswith("dkn"):                           # v3: dkn / dknd arms come from run_dkn.py (keep_ids of the record are authoritative)
        assert keep.tolist() == R.keep_ids(DS, fam, arm, SEED, K_full).tolist(), "keep_ids != run.py ranking"
    rec = R.CFG["datasets"][DS]["families"][fam]["recipe"]
    assert rec == rec_js["recipe"], (rec, rec_js["recipe"])
    t = time.time()
    if rec["kind"] == "adam_l1":
        fwd, meta = R.train_dcbm(F, keep.numpy(), SEED, rec, data)
        cl = closure(fwd)
        out = {"W": cl["W"].cpu().float(), "b": cl["b"].cpu().float(),
               "scaler_mean": cl["mu"].cpu().float(), "scaler_scale": cl["sd"].cpu().float()}
        meta["standardization"] = "StandardScaler re-fit on train softmax over the K kept concepts (scaler_mean/scaler_scale)"
    else:
        fwd, meta = R.train_saga(F, keep.numpy(), SEED, rec, data)
        cl = closure(fwd)
        out = {"W": cl["W"].cpu().float(), "b": cl["b"].cpu().float()}
        meta["standardization"] = "deployed proj_mean/proj_std restricted to keep"
    meta.update(recipe=rec, seed=SEED, train_s=time.time() - t, slurm_job=os.environ.get("SLURM_JOB_ID"),
                recorded_clean=rec_js["clean"], source="E22 retrain via run.py (run_explanation_pruned.py)")
    hp.parent.mkdir(parents=True, exist_ok=True)
    tmp = hp.with_suffix(".tmp")
    torch.save({"keep": keep, **out, "meta": meta}, tmp)
    tmp.rename(hp)
    print(f"[train] {fam} {arm}: {meta} ({time.time() - T0:.0f}s)", flush=True)
    return hp


def _shim(keep, W, b, acts, meta, head_file, recorded):
    """Shim with the Family interface explain() needs: core.std_acts_from_emb(x, art) -> standardized
    activations of the K kept concepts (the pruned head's input); logits(x)."""
    G = SimpleNamespace(core=SimpleNamespace(std_acts_from_emb=lambda z, _a: acts(z)), art=None,
                        device="cpu", keep=keep, W=W.float(), b=b.float(), meta=meta, head_file=str(head_file),
                        recorded_clean=recorded)
    G.logits = lambda z: acts(z) @ G.W.t() + G.b
    return G


def cub_head(F, fam, arm, data):
    if fam == "salfcbm":
        hp = heads_dir(fam) / f"{arm}_seed{SEED}.pt"
    else:
        with torch.enable_grad():                          # run_model is no_grad; training needs autograd
            hp = retrain(F, fam, arm, data)
    h = torch.load(hp, map_location="cpu")
    keep = h["keep"].long()
    if fam == "dcbm":
        art = R.sliced_art(F.art, keep)
        mu, sd = h["scaler_mean"], h["scaler_scale"]
        acts = lambda z: (F.core.raw_acts_from_emb(z.float(), art) - mu) / sd
    elif fam in ("lfcbm", "pcbm"):
        art = R.sliced_art(F.art, keep)
        acts = lambda z: F.core.std_acts_from_emb(z.float(), art)
    else:                                                   # feature family: deployed standardization, slice
        acts = lambda z: F.core.std_acts_from_emb(z.float(), F.art)[:, keep]
    meta = h.get("meta", {})
    meta.setdefault("standardization", "deployed proj_mean/proj_std restricted to keep (run_feature.py)")
    rec = json.loads((R.out_dir(DS, fam) / "runs" / f"{arm}_seed{SEED}.json").read_text())["clean"]
    return _shim(keep, h["W"], h["b"], acts, meta, hp, rec)


def imagenet_head(F, fam, arm, _data=None):
    if fam == "dcbm":
        hp = EXP / "imagenet_pruned_bank_deployed_retrain" / "runs" / f"{arm}_seed{SEED}.pt"
        h = torch.load(hp, map_location="cpu", weights_only=False)
        keep = torch.as_tensor(h["keep_ids"]).long()
        W, b = h["head_state"]["linear.weight"], h["head_state"]["linear.bias"]
        mu = torch.as_tensor(h["scaler"].mean_, dtype=torch.float32)
        sd = torch.as_tensor(h["scaler"].scale_, dtype=torch.float32)
        art = R.sliced_art(F.art, keep)                     # softmax over the kept centroids (run.py::_acts)
        acts = lambda z: (F.core.raw_acts_from_emb(z.float(), art) - mu) / sd
        rows = [json.loads(line) for f in ("eval_results.jsonl", "eval_results_vast.jsonl")   # v3: Vast fills too
                if (EXP / "imagenet_pruned_bank_deployed_retrain" / f).exists()
                for line in (EXP / "imagenet_pruned_bank_deployed_retrain" / f).read_text().splitlines()]
        [rec] = [r["clean"] for r in rows if r["arm"] == arm and r["seed"] == SEED]
        meta = {"standardization": "sklearn StandardScaler of the retrain run (softmax over the K kept centroids)",
                "config": h.get("config"), "train_context": h.get("context")}
    elif fam in IMN_FAMRET:
        sub, mdir = IMN_FAMRET[fam]
        hp = DATA_DIR / "pruned_family_retrain" / sub / f"{arm}_seed{SEED}.head.pt"
        h = torch.load(hp, map_location="cpu")
        keep = torch.as_tensor(h["keep"]).long()
        W, b = h["W"], h["b"]
        core = importlib.import_module("cbm.families").import_core(fam)
        art = R.sliced_art(core.load_artifacts(EXP / mdir, device="cpu"), keep)
        acts = lambda z: core.std_acts_from_emb(z.float(), art)
        js = json.loads((EXP / "imagenet_pruned_concepts_family_retrain" / "runs" / sub / f"{arm}_seed{SEED}.json")
                        .read_text())
        assert js["keep_ids"] == keep.tolist()
        rec = js["clean"]
        meta = {"standardization": f"{mdir} proj_mean/proj_std restricted to keep (retrain concept layer)",
                "recipe": js["recipe"], "train_slurm_job": js.get("slurm_job")}
    else:                                                   # salfcbm, run_feature.py heads
        hp = heads_dir(fam) / f"{arm}_seed{SEED}.pt"
        h = torch.load(hp, map_location="cpu")
        keep = h["keep"].long()
        W, b = h["W"], h["b"]
        acts = lambda z: F.core.std_acts_from_emb(z.float(), F.art)[:, keep]
        rec = json.loads((R.out_dir(DS, fam) / "runs" / f"{arm}_seed{SEED}.json").read_text())["clean"]
        meta = dict(h.get("meta", {}), standardization="deployed proj_mean/proj_std restricted to keep (run_feature.py)")
    return _shim(keep, W, b, acts, meta, hp, rec)


@torch.no_grad()
def predict(G, x):
    return torch.cat([G.logits(x[s:s + 4096]).argmax(1).cpu() for s in range(0, len(x), 4096)])


# ------------------------------------------------------------------ phase 2
def explain_multi(G, W, x, classes, ks, bs: int = 2048):
    """run_explanation_detail.explain at kmax = max(ks); top-k share for every k in ks.
    Per class vector: (top-kmax idx [N,kmax], ncc [N], {k: top-k share [N]})."""
    kmax = max(ks)
    out = [([], [], {k: [] for k in ks}) for _ in classes]
    for s in range(0, len(x), bs):
        a = G.core.std_acts_from_emb(x[s:s + bs].to(G.device).float(), G.art).float().cpu()
        for (top, ncc, share), cls in zip(out, classes):
            phi = W[cls[s:s + bs]] * a
            t = topk_stable(phi, kmax)
            mag = phi.abs()
            tot = mag.sum(1).clamp_min(1e-12)
            cum = mag.sort(1, descending=True).values.cumsum(1)
            top.append(t)
            ncc.append((cum < RED.TAU * tot.unsqueeze(1)).sum(1) + 1)
            g = mag.gather(1, t)
            for k in ks:
                share[k].append(g[:, :k].sum(1) / tot)
    return [(torch.cat(t), torch.cat(n), {k: torch.cat(v) for k, v in sh.items()}) for t, n, sh in out]


def overlap_stats(Dfull, Adep, Arestr, keep_mask):
    """Dfull [N,k] full-concept ids shown by the pruned head; Adep [N,k] deployed clean true-class top-k."""
    k = Dfull.shape[1]
    inter = (Dfull.unsqueeze(2) == Adep.unsqueeze(1)).any(2).sum(1).float()
    avail = keep_mask[Adep].sum(1).float()
    m = avail > 0
    return {"dep_share": float((inter / k).mean()),
            "dep_jaccard": float(jaccard(Dfull, Adep).mean()),
            "dep_share_renorm": float((inter[m] / avail[m]).mean()) if m.any() else None,
            "dep_jaccard_restricted": float(jaccard(Dfull, Arestr).mean()),
            "dep_avail_mean": float(avail.mean())}


KEYS = ["flip_rate", "shown_jaccard", "con_jaccard_kept", "shown_jaccard_flipped", "wrongclass_jaccard_flipped",
        "top5_share_true_corr", "top5_share_shown_corr"]
DEP_KEYS = ["dep_share", "dep_jaccard", "dep_share_renorm", "dep_jaccard_restricted", "dep_avail_mean"]


@torch.no_grad()
def detail(Fdep, G, W, ids, x, y, ks, dep=None, tag=""):
    """Per-k cells + severity means for head G on its clean-correct population (ids, x, y).
    dep = (Adep [N,kmax], Arestr [N,kmax], keep_mask, keep) for the overlap with the deployed explanation."""
    [(A, ncc_cl, sh_cl)] = explain_multi(G, W, x, [y], ks)
    clean = {k: {"ncc_true": _stats(ncc_cl), "top5_share_true": float(sh_cl[k].mean())} for k in ks}
    if dep is not None:
        Adep, Arestr, keep_mask, keep = dep
        for k in ks:
            clean[k].update(overlap_stats(keep[A[:, :k]], Adep[:, :k], Arestr[:, :k], keep_mask))
    row = {i: n for n, i in enumerate(ids)}
    cells = {k: {} for k in ks}
    for c in resolve_corruptions(CFG_T["corruption_set"]):
        for s in CFG_T["severities"]:
            cids, xc = Fdep.test_cell(c, s)[:2]
            kp = [n for n, i in enumerate(cids) if i in row]
            idx = torch.tensor([row[cids[n]] for n in kp])
            xc, yc = xc[kp], y[idx]
            yhat = predict(G, xc)
            [(C, ncc_y, sh_y), (D, ncc_s, sh_s)] = explain_multi(G, W, xc, [yc, yhat], ks)
            fl = yhat != yc
            Bf = explain_multi(G, W, x[idx][fl], [yhat[fl]], ks)[0][0] if fl.any() else None
            Ac = A[idx]
            for k in ks:
                a_, c_, d_ = Ac[:, :k], C[:, :k], D[:, :k]
                j_shown = jaccard(a_, d_)
                r = {"n": len(idx), "n_flipped": int(fl.sum()), "flip_rate": float(fl.float().mean()),
                     "shown_jaccard": float(j_shown.mean()),
                     "con_jaccard_kept": float(jaccard(a_[~fl], c_[~fl]).mean()) if (~fl).any() else None,
                     "shown_jaccard_flipped": float(j_shown[fl].mean()) if fl.any() else None,
                     "wrongclass_jaccard_flipped": float(jaccard(Bf[:, :k], d_[fl]).mean()) if fl.any() else None,
                     "ncc_true_clean": _stats(ncc_cl[idx]), "ncc_true_corr": _stats(ncc_y),
                     "ncc_shown_corr": _stats(ncc_s),
                     "top5_share_true_clean": float(sh_cl[k][idx].mean()), "top5_share_true_corr": float(sh_y[k].mean()),
                     "top5_share_shown_corr": float(sh_s[k].mean())}
                if dep is not None:
                    r.update(overlap_stats(keep[d_], Adep[idx][:, :k], Arestr[idx][:, :k], keep_mask))
                cells[k][f"{c}_s{s}"] = r
        r = cells[max(ks)][f"{c}_s{s}"]
        print(f"[expl] {tag} {c}: s5 flip={r['flip_rate']:.3f} shown@{max(ks)}={r['shown_jaccard']:.3f} "
              f"({time.time() - T0:.0f}s)", flush=True)
    keys = KEYS + (DEP_KEYS if dep is not None else [])

    def agg(cs, k):
        m = {}
        for key in keys:
            v = [cells[k][c][key] for c in cs if cells[k][c][key] is not None]
            m[key] = sum(v) / len(v) if v else None
        for key in ("ncc_true_corr", "ncc_shown_corr"):
            m[key] = sum(cells[k][c][key]["mean"] for c in cs) / len(cs)
        return m
    out = {}
    for k in ks:
        sev = {f"sev{s}": agg([c for c in cells[k] if c.endswith(f"_s{s}")], k) for s in CFG_T["severities"]}
        out[k] = {"clean": clean[k], "per_severity": sev, "mean_corrupted": agg(list(cells[k]), k), "cells": cells[k]}
    return out


def out_path(fam, tag, k, ks) -> Path:
    suf = "" if DS == "cub" else f"_top{k}"
    root = Path(os.environ["E22_OUT_ROOT"]) / DS / fam if os.environ.get("E22_OUT_ROOT") else R.out_dir(DS, fam)
    root.mkdir(parents=True, exist_ok=True)                 # E22_OUT_ROOT: verification reruns outside results/
    return root / f"explanation_detail_{tag}{suf}.json"


@torch.no_grad()
def run_deployed(fam, Fdep, ks, force):
    """Deployed reference at every k (ImageNet). k = 5 must reproduce the stored concept_topk_stability json."""
    outs = {k: out_path(fam, "deployed", k, ks) for k in ks}
    if all(p.exists() for p in outs.values()) and not force:
        print(f"[skip] deployed {fam}")
        return
    Wd = head_weights(Fdep)
    ids, x, y = Fdep.clean("test")
    pred = predict(Fdep, x)
    ok = pred == y
    ids = [i for i, o in zip(ids, ok.tolist()) if o]
    x, y = x[ok], y[ok]
    res = detail(Fdep, Fdep, Wd, ids, x, y, ks, tag=f"{fam} deployed")
    stored = json.loads((TOPK_DIR / DS / f"{fam}_explanation_detail.json").read_text())
    for k in ks:
        check = None
        if k == int(stored["topk"]):
            diffs = [abs(res[k]["cells"][c][m] - stored["cells"][c][m]) for c in stored["cells"]
                     for m in ("flip_rate", "shown_jaccard")]
            check = {"stored": str(TOPK_DIR / DS / f"{fam}_explanation_detail.json"), "n_pop_stored": stored["n_pop"],
                     "n_pop": len(ids), "max_abs_diff_flip_shown": max(diffs),
                     "pass": stored["n_pop"] == len(ids) and max(diffs) < 1e-6}
            print(f"[check] deployed {fam} k={k}: {check}", flush=True)
        summ = {"dataset": DS, "family": fam, "arm": "deployed", "model_dir": str(Fdep.model_dir), "K": int(Wd.shape[1]),
                "topk": k, "tau": RED.TAU, "stored_check": check,
                "population": "full test, clean-correct under the deployed head; flipped = corrupted prediction != y",
                "n_pop": len(ids), **res[k], "git_sha": TS.git_sha(), "slurm_job": os.environ.get("SLURM_JOB_ID")}
        outs[k].write_text(json.dumps(summ, indent=1))
        print(f"[done] {outs[k]} ({time.time() - T0:.0f}s)", flush=True)


@torch.no_grad()
def run_model(fam, K, arm, Fdep, data, ks, force):
    if arm.startswith(("dkd", "dkn")):                       # v3 (2026-11-24): train-pool / relative-shift arms keep their arm name
        tag = f"{arm}_seed{SEED}"
    else:
        tag = f"K{K}_seed{SEED}" if arm.startswith("dk") else f"randK{K}_seed{SEED}"
    outs = {k: out_path(fam, tag, k, ks) for k in ks}
    if all(p.exists() for p in outs.values()) and not force:
        print(f"[skip] {fam} {arm}")
        return
    G = (cub_head if DS == "cub" else imagenet_head)(Fdep, fam, arm, data)
    keep = G.keep
    assert len(keep) == K
    ids, x, y = Fdep.clean("test")
    pred = predict(G, x)
    clean_acc = float((pred == y).float().mean())
    rec = G.recorded_clean
    check = {"clean_acc": clean_acc, "recorded_clean": rec, "abs_diff": abs(clean_acc - rec), "tol": TOL,
             "pass": abs(clean_acc - rec) <= TOL}
    print(f"[check] {fam} {arm}: clean {clean_acc:.4f} recorded {rec:.4f} pass={check['pass']}", flush=True)
    if not check["pass"]:
        outs[max(ks)].with_suffix(".MISMATCH.json").write_text(json.dumps(check, indent=1))
        return
    # deployed clean true-class explanation (full concept ids) + restricted re-ranking among kept
    kmax = max(ks)
    Wd = head_weights(Fdep)
    keep_mask = torch.zeros(Wd.shape[1], dtype=torch.bool)
    keep_mask[keep] = True
    ok = pred == y
    ids = [i for i, o in zip(ids, ok.tolist()) if o]
    x, y = x[ok], y[ok]
    [(Adep, _, _)] = explain_multi(Fdep, Wd, x, [y], ks)
    a_dep = torch.cat([Fdep.core.std_acts_from_emb(x[s:s + 2048].float(), Fdep.art).float().cpu()
                       for s in range(0, len(x), 2048)])
    Arestr = keep[topk_stable((Wd[y] * a_dep)[:, keep], kmax)]
    del a_dep
    res = detail(Fdep, G, G.W, ids, x, y, ks, dep=(Adep, Arestr, keep_mask, keep), tag=f"{fam} {arm}")
    for k in ks:
        summ = {"dataset": DS, "family": fam, "arm": arm, "seed": SEED, "head_file": G.head_file,
                "model_dir": str(Fdep.model_dir), "K": int(len(keep)), "K_full": int(Wd.shape[1]), "topk": k,
                "tau": RED.TAU, "keep_ids": keep.tolist(), "clean_check": check,
                "standardization": G.meta.get("standardization"),
                "population": "full test, clean-correct under the pruned head; reference = pruned head's own clean "
                              "true-class top-k among the K kept concepts; flipped = corrupted prediction != y",
                "n_pop": len(ids), **res[k], "git_sha": TS.git_sha(), "slurm_job": os.environ.get("SLURM_JOB_ID")}
        outs[k].write_text(json.dumps(summ, indent=1))
        print(f"[done] {outs[k]} n_pop={len(ids)} ({time.time() - T0:.0f}s)", flush=True)


def main():
    global DS
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cub", choices=sorted(MODELS))
    ap.add_argument("--only", nargs="*", help="fam:arm list, e.g. dcbm:dk256 pcbm:rand84 (deployed: fam:deployed)")
    ap.add_argument("--topk", nargs="*", type=int, default=None, help="default: 5 (cub), 1 3 5 (imagenet)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    DS = a.dataset
    ks = tuple(sorted(a.topk)) if a.topk else TOPKS[DS]
    assert DS != "cub" or ks == (5,), "CUB outputs carry no _top<k> suffix; keep top-5"
    assert sorted(resolve_corruptions(CFG_T["corruption_set"])) == sorted(R.CFG["corruptions"])
    todo = [(f, K, f"{p}{K}") for f, K in MODELS[DS] for p in ("dk", "rand")]
    if DS == "imagenet":                                    # deployed reference first, once per family
        todo = [t for f, K in MODELS[DS] for t in [(f, None, "deployed"), (f, K, f"dk{K}"), (f, K, f"rand{K}")]]
        todo = [t for n, t in enumerate(todo) if t not in todo[:n]]   # one deployed entry per family
    if a.only:                                              # v3: any fam:arm, not only the MODELS grid (dkd / dknd arms)
        import re as _re
        todo = [(f, (None if arm == "deployed" else int(_re.sub(r"\D", "", arm))), arm)
                for f, arm in (o.split(":", 1) for o in a.only)]
    cache = {}
    for fam, K, arm in todo:
        if fam not in cache:
            set_all_seeds(SEED)
            F = Family(DS, fam, device="cpu")
            cache = {fam: (F, R.load_data(F) if DS == "cub" and fam != "salfcbm" else None)}
        if arm == "deployed":
            run_deployed(fam, cache[fam][0], ks, a.force)
        else:
            run_model(fam, K, arm, *cache[fam], ks, a.force)
    print(f"[all done] ({time.time() - T0:.0f}s)")


if __name__ == "__main__":
    main()

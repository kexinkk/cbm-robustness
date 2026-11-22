#!/usr/bin/env python
"""Pruned-concept head retrain for the feature families (CFM, SALF-CBM, SL-CBM), CUB + ImageNet.

Six-family extension of run.py (outline E1 + E2). Same arms, d_k definition, eval cells and
output format (results/<ds>/<fam>/{dk_grids.npz, deployed.json, runs/<arm>_seed<s>.json +
.correct.npz}), so aggregate.py's helpers read both. Config: config_six.yaml.

Feature families read their own cached concept activations through Family(ds, fam):
raw_acts_from_emb = identity, std_acts_from_emb = deployed train standardization. The deployed
concept layer stays; the head is retrained on the kept columns with the family's own recipe:
  CFM      L-BFGS multinomial logistic, mean CE + l2 ||W||^2 (lp.core.fit_logistic, cfm_baseline)
  SALF     GLM-SAGA elastic net (alpha .99, step .1, zero init, final path point); CUB = one call
           of 5000 epochs (cub_salfcbm/run.py), ImageNet = 80 epochs on the full 1.15M pooled train
           in self-paced resumable chunks (imagenet_salfcbm/train_vit.py stage_head)
  SL-CBM   Linear head on h = LayerNorm(c) (deployed LN kept, so kept columns are still normalized
           with all 112 concepts), CE, Adam 3e-4, batch 8, class-balanced sampler with replacement,
           60 epochs, last epoch (train_slcbm.py optimizer + schedule; the deployed head was trained
           jointly with the concept layer and with augmentation, so this is a head-only refit)

Phases (skip-if-exists everywhere):
  dk       d_k grids on the test pool and on the corrupted-train pool (+ live mask)
  sweep    CFM ImageNet only: l2 on val (cfm_baseline protocol, full K)
  train    one (fam, arm, seed) per call or per shard -> head file under DATA_DIR
  eval     each cell loaded once, every finished head + the deployed head scored
Version 1, 2026-10-30.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from cbm.families import Family
from datasets.paths import DATA_DIR
from common.seeding import set_all_seeds

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()
CFG = yaml.safe_load((HERE / "config_six.yaml").read_text())
HEADS = DATA_DIR / "pruned_concepts_retrain_xfamily"
CORRS, SEVS, SEV = CFG["corruptions"], CFG["severities"], CFG["headline_severity"]


def fc(ds, fam):
    return CFG["datasets"][ds]["families"][fam]


def out_dir(ds, fam) -> Path:
    return HERE / "results" / ds / fam


def head_path(ds, fam, arm, seed) -> Path:
    return HEADS / ds / fam / "heads" / f"{arm}_seed{seed}.pt"


def budget_left():
    return float(os.environ.get("TIME_BUDGET_S", 1e9)) - (time.time() - T0)


# ------------------------------------------------------------------ d_k
def clean_train_pool(F):
    """Clean reference for the corrupted-train cells: train_cells/clean_subset.pt when the tree
    has one (ImageNet: the 50k fit pool the train cells were made from), else clean('train')."""
    loader_root = {"cfm": None, "salfcbm": DATA_DIR / "salfcbm_feats", "slcbm": DATA_DIR / "slcbm_feats"}[F.fam]
    from cbm.feature_family import FEAT_ROOT
    root = loader_root or FEAT_ROOT
    p = root / F.feat_ds / "train_cells" / "clean_subset.pt"
    if p.exists():
        d = torch.load(p, map_location="cpu", weights_only=False)
        return list(d["image_ids"]), d[F.core.FEATURE_KEY].float(), str(p)
    ids, X, _ = F.clean("train")
    return ids, X, "clean('train')"


@torch.no_grad()
def phase_dk(ds, fam):
    o = out_dir(ds, fam)
    if (o / "dk_grids.npz").exists():
        print(f"[skip] {o / 'dk_grids.npz'}")
        return
    F = Family(ds, fam, device="cpu")
    ids_te, Xte, _ = F.clean("test")
    pos = {i: k for k, i in enumerate(ids_te)}
    ids_tr, Xtr, src = clean_train_pool(F)
    tpos = {i: k for k, i in enumerate(ids_tr)}
    K = Xte.shape[1]
    g_te = np.zeros((K, len(CORRS), len(SEVS)), np.float32)
    g_tr = np.zeros_like(g_te)
    n_tr = None
    for ci, c in enumerate(CORRS):
        for si, s in enumerate(SEVS):
            cid, cz = F.test_cell(c, s)[:2]
            idx = torch.as_tensor([pos[i] for i in cid])
            assert len(idx) == len(ids_te)
            g_te[:, ci, si] = (cz.float() - Xte[idx]).abs().mean(0).numpy()
            tid, tz, _ = F.train_cell(c, s)
            tidx = torch.as_tensor([tpos[i] for i in tid])
            n_tr = len(tidx)
            g_tr[:, ci, si] = (tz.float() - Xtr[tidx]).abs().mean(0).numpy()
        print(f"[dk] {ds}/{fam} {c} ({time.time() - T0:.0f}s)", flush=True)
    live = (Xte != 0).any(0).numpy() if fam == "cfm" else np.ones(K, bool)
    meta = {"K": K, "n_live": int(live.sum()), "n_dead_clean_test": int((~live).sum()),
            "n_test": len(ids_te), "n_train_pool": n_tr, "train_clean_source": src}
    if fam == "cfm":                                    # cross-check vs the genericity d_k table
        from scipy.stats import spearmanr
        z = np.load(REPO / "experiments" / f"{ds}_cfm_genericity" / "shift_grids.npz")
        order = [[str(f) for f in z["families"]].index(c) for c in CORRS]     # their family order differs
        assert [int(s) for s in z["severities"]] == SEVS
        gz = z["dk_grid"][:, order]
        meta["vs_genericity_grid_max_abs"] = float(np.nanmax(np.abs(gz - g_te)))
        meta["vs_genericity_rho"] = float(spearmanr(np.nanmean(gz, axis=(1, 2)), g_te.mean(axis=(1, 2)))[0])
    from scipy.stats import spearmanr
    meta["rho_test_vs_train_pool"] = float(spearmanr(g_te.mean(axis=(1, 2)), g_tr.mean(axis=(1, 2)))[0])
    o.mkdir(parents=True, exist_ok=True)
    np.savez(o / "dk_grids.npz", dk_test=g_te, dk_train=g_tr, live=live,
             families=np.array(CORRS), severities=np.array(SEVS))
    (o / "dk_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[dk] wrote {o / 'dk_grids.npz'} {meta}")


# ------------------------------------------------------------------ arms
def split_arm(arm):
    if arm == "full":
        return "full", None
    if arm.startswith("loco_"):
        held, K = arm.removeprefix("loco_").rsplit("_", 1)
        return f"loco_{held}", int(K)
    for p in ("dkd", "dk", "rand"):
        if arm.startswith(p) and arm[len(p):].isdigit():
            return p, int(arm[len(p):])
    raise ValueError(arm)


def keep_ids(ds, fam, arm, seed):
    z = np.load(out_dir(ds, fam) / "dk_grids.npz")
    live = np.flatnonzero(z["live"])
    pre, K = split_arm(arm)
    if pre == "full":
        return live
    if pre == "rand":
        r = live[np.random.RandomState(1000 + seed).permutation(len(live))]
    elif pre == "dk":
        r = live[np.argsort(z["dk_test"][live].mean(axis=(1, 2)), kind="stable")]
    elif pre == "dkd":
        r = live[np.argsort(z["dk_train"][live].mean(axis=(1, 2)), kind="stable")]
    else:
        held = pre.removeprefix("loco_")
        cols = [i for i, f in enumerate(z["families"]) if str(f) != held]
        assert len(cols) == len(CORRS) - 1, held
        r = live[np.argsort(z["dk_train"][live][:, cols].mean(axis=(1, 2)), kind="stable")]
    return np.sort(r[:K])


def all_cells(ds, fam):
    f = fc(ds, fam)
    seeds = CFG["seeds"]
    cells = [("full", s) for s in f.get("full_seeds", seeds)]
    for K in f["ks"]:
        cells += [(f"{a}{K}", s) for a in ("dk", "rand") for s in seeds]
    ls = f.get("loco_seeds", seeds)
    for K in f["ks"][-CFG["loco_ks"]:]:
        cells += [(f"dkd{K}", s) for s in ls]
        cells += [(f"loco_{c}_{K}", s) for c in CORRS for s in ls]
    return cells


# ------------------------------------------------------------------ data
_DATA = {}


def train_data(F):
    """(Xtr raw [N,K_full], ytr, Xva, yva) for the head fit (CPU)."""
    key = (F.ds, F.fam)
    if key in _DATA:
        return _DATA[key]
    if F.ds == "imagenet" and F.fam == "salfcbm":
        _DATA[key] = salf_imagenet_pool()
    else:
        _, Xtr, ytr = F.clean("train")
        _, Xva, yva = F.clean("val")
        _DATA[key] = (Xtr, ytr, Xva, yva)
    return _DATA[key]


def salf_imagenet_pool():
    """Exactly stage_head's pool: full train (1.15M) + val (128k) ids of dcbm load_emb_split, pooled_seed2."""
    from cbm.dcbm.core import load_emb_split
    from cbm.feature_family import class_list
    cache = DATA_DIR / "salfcbm" / "imagenet" / "clip_vitb16_cc-1" / "pooled_seed2"
    tr_ids, _, ytr, classes = load_emb_split("imagenet", "train")
    va_ids, _, yva, _ = load_emb_split("imagenet", "val")
    assert classes == class_list("imagenet", DATA_DIR / "salfcbm_feats")
    pos = {i: k for k, i in enumerate(tr_ids)}
    vpos = {i: k for k, i in enumerate(va_ids)}
    K = None
    Xtr = Xva = None
    seen = 0
    for p in sorted(cache.glob("[0-9]*.pt")):
        b = torch.load(p, map_location="cpu", weights_only=False)
        if Xtr is None:
            K = b["pooled"].shape[1]
            Xtr = torch.empty(len(tr_ids), K, dtype=torch.float16)
            Xva = torch.empty(len(va_ids), K, dtype=torch.float16)
        it = [(k, pos[i]) for k, i in enumerate(b["image_ids"]) if i in pos]
        iv = [(k, vpos[i]) for k, i in enumerate(b["image_ids"]) if i in vpos]
        if it:
            Xtr[[j for _, j in it]] = b["pooled"][[k for k, _ in it]]
        if iv:
            Xva[[j for _, j in iv]] = b["pooled"][[k for k, _ in iv]]
        seen += len(b["image_ids"])
        del b
    assert seen == len(tr_ids) + len(va_ids), (seen, len(tr_ids) + len(va_ids))
    print(f"[pool] salf imagenet train {tuple(Xtr.shape)} val {tuple(Xva.shape)} ({time.time() - T0:.0f}s)", flush=True)
    return Xtr, ytr, Xva, yva


def standardize(X, mu, sd, keep, device="cpu", chunk=100_000):
    """((X[:, keep] - mu[keep]) / sd[keep]) in fp32, chunked; mu/sd = deployed (any shape [...,K])."""
    k = torch.as_tensor(keep, dtype=torch.long)
    m, s = mu.reshape(-1)[k].float(), sd.reshape(-1)[k].float()
    return torch.cat([((X[i:i + chunk][:, k].float() - m) / s).to(device) for i in range(0, len(X), chunk)])


# ------------------------------------------------------------------ heads
def fit_lbfgs(F, keep, seed, rec):
    from references.core import fit_logistic
    Xtr, ytr, Xva, yva = train_data(F)
    l2 = rec["l2"]
    if l2 == "from_sweep":
        l2 = json.loads((out_dir(F.ds, F.fam) / "l2_selection.json").read_text())["l2"]
    Xs = standardize(Xtr, F.art["proj_mean"], F.art["proj_std"], keep, DEVICE)
    C = int(ytr.max()) + 1
    W, b = fit_logistic(Xs, ytr, C, l2=float(l2), seed=seed, device=DEVICE, max_iter=rec["max_iter"])
    del Xs
    with torch.no_grad():
        va = standardize(Xva, F.art["proj_mean"], F.art["proj_std"], keep, DEVICE)
        vacc = float(((va @ W.t() + b).argmax(1).cpu() == yva).float().mean())
    return W.cpu(), b.cpu(), {"l2": float(l2), "val_acc": vacc}, True


def fit_saga(F, keep, seed, rec, chunked):
    from cbm.lfcbm.core import add_lfcbm_to_path
    add_lfcbm_to_path()
    from glm_saga.elasticnet import IndexedTensorDataset, glm_saga
    from torch.utils.data import DataLoader, TensorDataset

    Xtr, ytr, Xva, yva = train_data(F)
    dev = DEVICE
    set_all_seeds(seed)                                  # == torch.manual_seed(seed) before Linear + loader
    tc = standardize(Xtr, F.art["proj_mean"], F.art["proj_std"], keep)
    vc = standardize(Xva, F.art["proj_mean"], F.art["proj_std"], keep)
    C = int(max(ytr.max(), yva.max())) + 1
    linear = torch.nn.Linear(tc.shape[1], C).to(dev)
    linear.weight.data.zero_()
    linear.bias.data.zero_()
    loader = DataLoader(IndexedTensorDataset(tc, ytr), batch_size=rec["batch_size"], shuffle=True)
    vloader = DataLoader(TensorDataset(vc, yva), batch_size=rec["batch_size"], shuffle=False)
    kw = dict(epsilon=1, k=1, val_loader=vloader, do_zero=False,
              metadata={"max_reg": {"nongrouped": float(rec["lam"])}}, n_ex=len(tc), n_classes=C)
    if not chunked:                                      # as cub_salfcbm/run.py: one call
        out = glm_saga(linear, loader, rec["step_size"], rec["n_iters"], rec["alpha"], verbose=0, **kw)
        p = out["path"][0]
        return p["weight"].cpu().float(), p["bias"].cpu().float(), {"val_acc": float(p["metrics"]["acc_val"]),
                                                                     "epochs": rec["n_iters"]}, True
    # resumable chunks (imagenet_salfcbm/train_vit.py stage_head / imagenet_pruned_concepts_family_retrain)
    arm_tag = head_path(F.ds, F.fam, "x", 0).parent.parent / "state"
    arm_tag.mkdir(parents=True, exist_ok=True)
    stem = f"{_CUR['arm']}_seed{seed}"
    state_path, prog_path = arm_tag / f"{stem}.saga_state.pt", arm_tag / f"{stem}.progress.json"
    done, state = 0, None
    if prog_path.exists() and state_path.exists():
        done = json.loads(prog_path.read_text())["epochs_done"]
        blob = torch.load(state_path, map_location="cpu")
        state = {"a_table": blob["a_table"], "w_grad_avg": blob["w_grad_avg"].to(dev),
                 "b_grad_avg": blob["b_grad_avg"].to(dev)}
        linear.load_state_dict(blob["linear"])
        print(f"resuming at epoch {done}", flush=True)
    per_epoch, params = None, None
    while done < rec["n_iters"]:
        n = 1 if per_epoch is None else max(0, min(rec["chunk_epochs"], rec["n_iters"] - done,
                                                   int((budget_left() - 150) / (per_epoch * 1.25))))
        if n == 0 or budget_left() < 300:
            print(f"wall budget reached at {done}/{rec['n_iters']}", flush=True)
            return None, None, None, False
        t0 = time.time()
        out = glm_saga(linear, loader, rec["step_size"], n, rec["alpha"], verbose=1, state=state, **kw)
        per_epoch = (time.time() - t0) / n
        state, params = out["state"], out["path"][0]
        done += n
        tmp = state_path.with_suffix(".tmp")
        torch.save({"a_table": state["a_table"].cpu(), "w_grad_avg": state["w_grad_avg"].cpu(),
                    "b_grad_avg": state["b_grad_avg"].cpu(),
                    "linear": {k: v.cpu() for k, v in linear.state_dict().items()}}, tmp)
        tmp.rename(state_path)
        prog_path.write_text(json.dumps({"epochs_done": done}))
        print(f"+{n} ep (~{per_epoch:.0f}s/ep) {done}/{rec['n_iters']} val {params['metrics']['acc_val']:.4f}", flush=True)
    if params is None:
        params = {"weight": linear.weight.detach(), "bias": linear.bias.detach(), "metrics": {"acc_val": float("nan")}}
    _CUR["cleanup"] = [state_path, prog_path]
    return (params["weight"].cpu().float(), params["bias"].cpu().float(),
            {"val_acc": float(params["metrics"]["acc_val"]), "epochs": done}, True)


def fit_slcbm(F, keep, seed, rec):
    """Head-only refit on raw h columns; folded into the standardized-column form for eval."""
    import torch.nn.functional as Fn
    Xtr, ytr, Xva, yva = train_data(F)
    k = torch.as_tensor(keep, dtype=torch.long)
    X = Xtr[:, k].float()
    set_all_seeds(seed)
    C = int(ytr.max()) + 1
    lin = torch.nn.Linear(X.shape[1], C)
    opt = torch.optim.Adam(lin.parameters(), lr=rec["lr"])
    w = 1.0 / torch.bincount(ytr, minlength=C).double()[ytr]
    g = torch.Generator().manual_seed(seed)
    for _ in range(rec["epochs"]):
        order = torch.multinomial(w, len(ytr), replacement=True, generator=g)
        for i in range(0, len(order), rec["batch_size"]):
            idx = order[i:i + rec["batch_size"]]
            opt.zero_grad()
            Fn.cross_entropy(lin(X[idx]), ytr[idx]).backward()
            opt.step()
    W, b = lin.weight.detach(), lin.bias.detach()
    mu, sd = F.art["proj_mean"].reshape(-1)[k].float(), F.art["proj_std"].reshape(-1)[k].float()
    W_s, b_s = W * sd, b + W @ mu                         # logits on standardized columns
    vacc = float(((Xva[:, k].float() @ W.t() + b).argmax(1) == yva).float().mean())
    return W_s, b_s, {"val_acc": vacc}, True


_CUR = {}


def train_cell(ds, fam, arm, seed, F):
    hp = head_path(ds, fam, arm, seed)
    if hp.exists():
        return True
    t = time.time()
    keep = keep_ids(ds, fam, arm, seed)
    rec = fc(ds, fam)["recipe"]
    _CUR.clear()
    _CUR["arm"] = arm
    if rec["kind"] == "logistic_lbfgs":
        W, b, meta, ok = fit_lbfgs(F, keep, seed, rec)
    elif rec["kind"] == "saga_single":
        W, b, meta, ok = fit_saga(F, keep, seed, rec, chunked=False)
    elif rec["kind"] == "saga_chunked":
        W, b, meta, ok = fit_saga(F, keep, seed, rec, chunked=True)
    elif rec["kind"] == "adam_ce_sampler":
        W, b, meta, ok = fit_slcbm(F, keep, seed, rec)
    else:
        raise ValueError(rec["kind"])
    if not ok:
        return False
    hp.parent.mkdir(parents=True, exist_ok=True)
    meta.update(nnz=int((W.abs() > 1e-5).sum()), recipe=rec, train_s=time.time() - t, device=DEVICE,
                slurm_job=os.environ.get("SLURM_JOB_ID"), slurm_array=os.environ.get("SLURM_ARRAY_TASK_ID"))
    tmp = hp.with_suffix(".tmp")
    torch.save({"keep": torch.as_tensor(keep), "W": W, "b": b, "meta": meta}, tmp)
    tmp.rename(hp)
    for p in _CUR.get("cleanup", []):
        p.unlink(missing_ok=True)
    print(f"[train] {ds}/{fam} {arm} s{seed}: K={len(keep)} {meta.get('val_acc', float('nan')):.4f} "
          f"({time.time() - t:.0f}s)", flush=True)
    return True


def phase_train(ds, fams, cells_file=None, shard=0, nshards=1):
    if cells_file:
        lines = [l.split() for l in Path(cells_file).read_text().splitlines() if l.strip()]
        todo = [(f, a, int(s)) for f, a, s in lines]
    else:
        todo = [(f, a, s) for f in fams for a, s in all_cells(ds, f)]
    todo = todo[shard::nshards]
    Fs = {}
    for fam, arm, seed in todo:
        if head_path(ds, fam, arm, seed).exists():
            continue
        if budget_left() < 120:
            print("time budget reached; resubmit to continue")
            return
        if fam not in Fs:
            Fs[fam] = Family(ds, fam, device="cpu")
        if not train_cell(ds, fam, arm, seed, Fs[fam]):
            return
    print(f"train shard {shard}/{nshards} done ({time.time() - T0:.0f}s)")


def phase_sweep(ds, fam):
    """cfm_baseline protocol: l2 grid on val, full K (resumable per grid point)."""
    from references.core import fit_logistic
    rec = fc(ds, fam)["recipe"]
    p = out_dir(ds, fam) / "l2_selection.json"
    sel = json.loads(p.read_text()) if p.exists() else {"val": {}}
    if "l2" in sel:
        print(f"[skip] {p}")
        return
    F = Family(ds, fam, device="cpu")
    Xtr, ytr, Xva, yva = train_data(F)
    keep = keep_ids(ds, fam, "full", 0)
    Xs = standardize(Xtr, F.art["proj_mean"], F.art["proj_std"], keep, DEVICE)
    va = standardize(Xva, F.art["proj_mean"], F.art["proj_std"], keep, DEVICE)
    sel.update(n_train=len(ytr), n_val=len(yva), K=len(keep),
               n_const_train=int((Xtr[:, torch.as_tensor(keep)].float().std(0) == 0).sum()))
    C = int(ytr.max()) + 1
    for l2 in rec["sweep_grid"]:
        if str(l2) in sel["val"]:
            continue
        if budget_left() < 600:
            print("budget; resubmit")
            break
        t = time.time()
        W, b = fit_logistic(Xs, ytr, C, l2=l2, seed=0, device=DEVICE, max_iter=rec["sweep_max_iter"])
        with torch.no_grad():
            sel["val"][str(l2)] = float(((va @ W.t() + b).argmax(1).cpu() == yva).float().mean())
        print(f"[sweep] l2={l2:g} val={sel['val'][str(l2)]:.4f} ({time.time() - t:.0f}s)", flush=True)
        out_dir(ds, fam).mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(sel, indent=1))
    if len(sel["val"]) == len(rec["sweep_grid"]):
        best = max(sel["val"], key=sel["val"].get)
        sel.update(l2=float(best), select_metric="val_acc", sweep_max_iter=rec["sweep_max_iter"])
        if best in (str(rec["sweep_grid"][0]), str(rec["sweep_grid"][-1])):
            sel["warning"] = "selected l2 at grid edge"
        p.write_text(json.dumps(sel, indent=1))
        print(f"[sweep] selected l2={best}")


# ------------------------------------------------------------------ eval
@torch.no_grad()
def phase_eval(ds, fam):
    F = Family(ds, fam, device="cpu")
    o = out_dir(ds, fam)
    (o / "runs").mkdir(parents=True, exist_ok=True)
    heads = {}
    for hp in sorted((HEADS / ds / fam / "heads").glob("*.pt")):
        arm, s = hp.stem.rsplit("_seed", 1)
        if not (o / "runs" / f"{arm}_seed{s}.json").exists():
            h = torch.load(hp, map_location="cpu")
            heads[(arm, int(s))] = {**h, "W": h["W"].to(DEVICE), "b": h["b"].to(DEVICE),
                                    "k": h["keep"].long().to(DEVICE)}
    do_dep = not (o / "deployed.json").exists()
    print(f"[eval] {ds}/{fam}: {len(heads)} heads, deployed={do_dep}", flush=True)
    if not heads and not do_dep:
        return
    mu = F.art["proj_mean"].reshape(-1).float().to(DEVICE)
    sd = F.art["proj_std"].reshape(-1).float().to(DEVICE)
    W_dep, b_dep = F.art["W_g"].float().to(DEVICE), F.art["b_g"].float().to(DEVICE)
    ids_te, _, yte = F.clean("test")
    pos = {i: k for k, i in enumerate(ids_te)}
    names = list(heads) + (["deployed"] if do_dep else [])
    cells = {n: {} for n in names}
    correct = {n: {} for n in names}

    def score(ids, X, key):
        idx = np.array([pos[i] for i in ids])
        assert len(idx) == len(yte)
        y = yte[idx].to(DEVICE)
        preds = {n: [] for n in names}
        for i in range(0, len(X), 10_000):
            Z = (X[i:i + 10_000].to(DEVICE).float() - mu) / sd
            for n in names:
                if n == "deployed":
                    lg = Z @ W_dep.t() + b_dep
                else:
                    h = heads[n]
                    lg = Z[:, h["k"]] @ h["W"].t() + h["b"]
                preds[n].append(lg.argmax(1))
        for n in names:
            ok = np.zeros(len(yte), bool)
            ok[idx] = (torch.cat(preds[n]) == y).cpu().numpy()
            cells[n][key] = float(ok.mean())
            if key == "clean" or key.endswith(f"_s{SEV}"):
                correct[n][key] = ok

    _, Xte, _ = F.clean("test")
    score(ids_te, Xte, "clean")
    for c in CORRS:
        for s in SEVS:
            cid, cz = F.test_cell(c, s)[:2]
            score(list(cid), cz, f"{c}_s{s}")
        print(f"[eval] {c} ({time.time() - T0:.0f}s)", flush=True)
    for n in names:
        sev = {s: float(np.mean([cells[n][f"{c}_s{s}"] for c in CORRS])) for s in SEVS}
        if n == "deployed":
            np.savez_compressed(o / "deployed.correct.npz", **{k: np.packbits(v) for k, v in correct[n].items()},
                                n=len(yte))
            (o / "deployed.json").write_text(json.dumps({"model_dir": str(F.model_dir), "clean": cells[n]["clean"],
                                                         "corrupt_by_sev": sev, "cells": cells[n]}))
            print(f"[deployed] {ds}/{fam}: clean {cells[n]['clean']:.4f} sev3 {sev[SEV]:.4f}")
            continue
        arm, seed = n
        h = heads[n]
        stem = o / "runs" / f"{arm}_seed{seed}"
        np.savez_compressed(f"{stem}.correct.npz", **{k: np.packbits(v) for k, v in correct[n].items()}, n=len(yte))
        Path(f"{stem}.json").write_text(json.dumps({
            "ds": ds, "family": fam, "arm": arm, "seed": seed, "K": int(len(h["keep"])),
            "keep_ids": h["keep"].tolist(), **h["meta"], "clean": cells[n]["clean"],
            "corrupt_sev3": sev[SEV], "corrupt_by_sev": sev, "cells": cells[n], "n_test": len(yte),
            "eval_slurm_job": os.environ.get("SLURM_JOB_ID")}, default=float))
    print(f"[eval] wrote {len(heads)} runs ({time.time() - T0:.0f}s)")


def write_cells(ds, fams, path):
    rows = [f"{f} {a} {s}" for f in fams for a, s in all_cells(ds, f) if not head_path(ds, f, a, s).exists()]
    Path(path).write_text("\n".join(rows) + ("\n" if rows else ""))
    print(f"{len(rows)} pending cells -> {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["dk", "sweep", "train", "eval", "cells"], required=True)
    p.add_argument("--ds", required=True)
    p.add_argument("--family", nargs="*", default=None)
    p.add_argument("--cells-file")
    p.add_argument("--shard", type=int, default=int(os.environ.get("SHARD_ID", 0)))
    p.add_argument("--nshards", type=int, default=int(os.environ.get("SHARD_COUNT", 1)))
    a = p.parse_args()
    fams = a.family or list(CFG["datasets"][a.ds]["families"])
    if a.phase == "dk":
        for f in fams:
            phase_dk(a.ds, f)
    elif a.phase == "sweep":
        for f in fams:
            phase_sweep(a.ds, f)
    elif a.phase == "train":
        phase_train(a.ds, fams, a.cells_file, a.shard, a.nshards)
    elif a.phase == "eval":
        for f in fams:
            phase_eval(a.ds, f)
    else:
        write_cells(a.ds, fams, a.cells_file)

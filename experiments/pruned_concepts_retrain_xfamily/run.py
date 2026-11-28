#!/usr/bin/env python
"""Retrain each family's deployed head on d_k-pruned concept sets (CUB), LOCO protocol.

Generalizes experiments/imagenet_pruned_concepts_family_retrain/run.py (LF/PCBM, GLM-SAGA)
and imagenet_pruned_bank_deployed_retrain/run.py::_train_resumable (DCBM, upstream Adam+L1)
to any dataset reachable through failure_analysis.families.Family. All data comes from
Family(ds, fam): clean("train"/"val"/"test"), test_cell, train_cell. The concept layer stays
the deployed one; only the kept concepts change.

  DCBM    bank C[keep]; softmax over the K kept concepts; StandardScaler re-fit on train;
          fresh LinearProbe, Adam, CE(one-hot) + lambda_1 ||W||_1, best val-loss epoch.
  LF/PCBM kept columns of the deployed projection, standardized with the deployed train
          mean/std of those columns; zero-init GLM-SAGA elastic net (alpha 0.99, step 0.1),
          final path point; epochs chunked 1 + chunk_epochs as the deployed stage-B runner.

Phases:
  --phase dk     --ds cub --family F   d_k grids on the test and train pools -> results/<ds>/<F>/dk_grids.npz
  --phase train  --ds cub [--family F] [--shard i --nshards n]   train+eval cells (skip-if-exists)
Arms: full | dk<K> | dkd<K> | rand<K> | loco_<c>_<K>  (see config.yaml). Version 1, 2026-10-30.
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
from common.runs import capture_context
from common.seeding import set_all_seeds

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
FAM_KEY = {"dcbm": "dcbm", "lfcbm": "lfcbm", "pcbm": "pcbm"}   # Family() names


def out_dir(ds, fam) -> Path:
    return HERE / "results" / ds / fam


# ------------------------------------------------------------------ concept layer
def raw_acts(F: Family, z: torch.Tensor) -> torch.Tensor:
    """Per-concept raw score used by d_k (independent across concepts)."""
    if F.fam == "dcbm":
        return F.core.presoftmax_acts_from_emb(z.float(), F.art)
    return F.core.raw_acts_from_emb(z.float(), F.art)


def sliced_art(art: dict, keep: torch.Tensor) -> dict:
    out = dict(art)
    for k in ("W_c", "cavs", "centroids", "intercepts"):
        if k in art:
            out[k] = art[k][keep]
    for k in ("norms", "norms_sq"):
        if k in art and torch.is_tensor(art[k]):
            out[k] = art[k][..., keep] if art[k].dim() > 1 else art[k][keep]
    out["proj_mean"] = art["proj_mean"][..., keep]
    out["proj_std"] = art["proj_std"][..., keep]
    return out


# ------------------------------------------------------------------ d_k
@torch.no_grad()
def phase_dk(ds, fam):
    F = Family(ds, FAM_KEY[fam], device="cpu")
    corrs, sevs = CFG["corruptions"], CFG["severities"]
    ids_te, Xte, _ = F.clean("test")
    pos = {i: k for k, i in enumerate(ids_te)}
    ids_tr, Xtr, _ = F.clean("train")
    r_te, r_tr = raw_acts(F, Xte), raw_acts(F, Xtr)
    K = r_te.shape[1]
    g_te = np.zeros((K, len(corrs), len(sevs)), np.float32)
    g_tr = np.zeros_like(g_te)
    for ci, c in enumerate(corrs):
        for si, s in enumerate(sevs):
            cid, cz = F.test_cell(c, s)[:2]
            idx = torch.as_tensor([pos[i] for i in cid])
            g_te[:, ci, si] = (raw_acts(F, cz) - r_te[idx]).abs().mean(0).numpy()
            tid, tz, src = F.train_cell(c, s)
            assert list(tid) == list(ids_tr), "train cell order != clean train order"
            g_tr[:, ci, si] = (raw_acts(F, tz) - r_tr).abs().mean(0).numpy()
        print(f"[dk] {fam} {c} done ({time.time() - T0:.0f}s)", flush=True)
    o = out_dir(ds, fam)
    o.mkdir(parents=True, exist_ok=True)
    np.savez(o / "dk_grids.npz", dk_test=g_te, dk_train=g_tr,
             families=np.array(corrs), severities=np.array(sevs))
    print(f"[dk] wrote {o / 'dk_grids.npz'} K={K}")


def ranking(ds, fam, pre, seed, K_full):
    if pre == "rand":
        if fam == "dcbm":
            return np.random.default_rng(seed).permutation(K_full)
        return np.random.RandomState(1000 + seed).permutation(K_full)
    z = np.load(out_dir(ds, fam) / "dk_grids.npz")
    if pre == "dk":
        return np.argsort(z["dk_test"].mean(axis=(1, 2)), kind="stable")
    if pre == "dkd":
        return np.argsort(z["dk_train"].mean(axis=(1, 2)), kind="stable")
    if pre.startswith("loco_"):
        held = pre.removeprefix("loco_")
        fams = [str(f) for f in z["families"]]
        keep = [i for i, f in enumerate(fams) if f != held]
        assert len(keep) == len(fams) - 1, held
        return np.argsort(z["dk_train"][:, keep, :].mean(axis=(1, 2)), kind="stable")
    raise ValueError(pre)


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


def keep_ids(ds, fam, arm, seed, K_full):
    pre, K = split_arm(arm)
    if pre == "full":
        return np.arange(K_full)
    return np.sort(ranking(ds, fam, pre, seed, K_full)[:K])


def all_cells(ds, fam):
    fc = CFG["datasets"][ds]["families"][fam]
    cells = [("full", s) for s in CFG["seeds"]]
    for K in fc["ks"]:
        for a in ("dk", "dkd", "rand"):
            cells += [(f"{a}{K}", s) for s in CFG["seeds"]]
        for c in CFG["corruptions"]:
            cells += [(f"loco_{c}_{K}", s) for s in CFG["seeds"]]
    return cells


# ------------------------------------------------------------------ heads
def train_dcbm(F, keep, seed, rec, data):
    """Upstream CBM.train recipe (cf. imagenet_pruned_bank_deployed_retrain::_train_resumable)."""
    import torch.nn.functional as Fn
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, TensorDataset

    from cbm.dcbm.persistence import LinearProbe

    art = sliced_art(F.art, torch.as_tensor(keep))
    acts = lambda z: F.core.raw_acts_from_emb(z.float(), art).double().numpy()   # softmax over kept
    (_, Xtr, ytr), (_, Xva, yva) = data["train"], data["val"]
    sc = StandardScaler().fit(acts(Xtr))
    n_cls = int(max(ytr.max(), yva.max())) + 1
    oh = lambda y: Fn.one_hot(y.long(), n_cls).float()
    Xt = torch.tensor(sc.transform(acts(Xtr)), dtype=torch.float32).to(DEVICE)
    Xv = torch.tensor(sc.transform(acts(Xva)), dtype=torch.float32).to(DEVICE)
    tl = DataLoader(TensorDataset(Xt, oh(ytr).to(DEVICE)), batch_size=rec["batch_size"], shuffle=True)
    vl = DataLoader(TensorDataset(Xv, oh(yva).to(DEVICE)), batch_size=rec["batch_size"], shuffle=True)
    ce = lambda o, t: -torch.sum(t * Fn.log_softmax(o, dim=1), dim=1).mean()
    set_all_seeds(seed)
    model = LinearProbe(Xt.shape[1], n_cls).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=rec["lr"])
    best, best_w = float("inf"), None
    for ep in range(rec["epochs"]):
        model.train()
        for bx, by in tl:
            opt.zero_grad()
            loss = ce(model(bx), by) + rec["lambda_1"] * torch.norm(model.linear.weight, p=1)
            loss.backward()
            opt.step()
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for bx, by in vl:
                tot += ce(model(bx), by).item() * len(bx)
                n += len(bx)
        if tot / n < best:
            best, best_w = tot / n, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_w)
    model.eval()
    W, b = model.linear.weight.detach(), model.linear.bias.detach()
    mu = torch.tensor(sc.mean_, dtype=torch.float32, device=DEVICE)
    sd = torch.tensor(sc.scale_, dtype=torch.float32, device=DEVICE)
    fwd = lambda z: ((F.core.raw_acts_from_emb(z.to(DEVICE).float(), art_dev) - mu) / sd) @ W.t() + b
    art_dev = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in art.items()}
    return fwd, {"best_val_loss": best, "nnz": int((W.abs() > 1e-5).sum())}


def train_saga(F, keep, seed, rec, data):
    from cbm.lfcbm.core import add_lfcbm_to_path
    add_lfcbm_to_path()
    from glm_saga.elasticnet import IndexedTensorDataset, glm_saga
    from torch.utils.data import DataLoader, TensorDataset

    art = {k: (v.to(DEVICE) if torch.is_tensor(v) else v)
           for k, v in sliced_art(F.art, torch.as_tensor(keep)).items()}
    std = lambda z: F.core.std_acts_from_emb(z.to(DEVICE).float(), art)
    (_, Xtr, ytr), (_, Xva, yva) = data["train"], data["val"]
    set_all_seeds(seed)
    with torch.no_grad():
        tc, vc = std(Xtr).cpu(), std(Xva).cpu()
    n_cls = int(max(ytr.max(), yva.max())) + 1
    linear = torch.nn.Linear(tc.shape[1], n_cls).to(DEVICE)
    linear.weight.data.zero_()
    linear.bias.data.zero_()
    loader = DataLoader(IndexedTensorDataset(tc, ytr), batch_size=rec["batch_size"], shuffle=True)
    vloader = DataLoader(TensorDataset(vc, yva), batch_size=rec["batch_size"], shuffle=False)
    done, state, params = 0, None, None
    while done < rec["n_iters"]:
        n = 1 if params is None else min(rec["chunk_epochs"], rec["n_iters"] - done)
        out = glm_saga(linear, loader, 0.1, n, 0.99, epsilon=1, k=1, val_loader=vloader,
                       do_zero=False, verbose=0,
                       metadata={"max_reg": {"nongrouped": float(rec["lam"])}},
                       n_ex=len(tc), n_classes=n_cls, state=state)
        state, params = out["state"], out["path"][0]
        done += n
    W, b = params["weight"].to(DEVICE).float(), params["bias"].to(DEVICE).float()
    fwd = lambda z: std(z) @ W.t() + b
    return fwd, {"val_acc": float(params["metrics"]["acc_val"]), "nnz": int((W.abs() > 1e-5).sum())}


@torch.no_grad()
def evaluate(F, fwd, data):
    _, Xte, yte = data["test"]
    pos = data["pos"]
    pred = lambda z: torch.cat([fwd(z[i:i + 4096]).argmax(1).cpu() for i in range(0, len(z), 4096)])
    cells, correct = {}, {}
    ok = (pred(Xte) == yte).numpy()
    cells["clean"], correct["clean"] = float(ok.mean()), ok
    for c in CFG["corruptions"]:
        for s in CFG["severities"]:
            cid, cz = F.test_cell(c, s)[:2]
            idx = np.array([pos[i] for i in cid])
            okc = np.zeros(len(yte), bool)
            okc[idx] = (pred(cz) == yte[idx]).numpy()
            assert len(idx) == len(yte)
            cells[f"{c}_s{s}"] = float(okc.mean())
            if s == CFG["headline_severity"]:
                correct[f"{c}_s{s}"] = okc
    return cells, correct


def load_data(F):
    d = {sp: F.clean(sp) for sp in ("train", "val", "test")}
    d["pos"] = {i: k for k, i in enumerate(d["test"][0])}
    return d


def run_cell(ds, fam, arm, seed, F, data):
    o = out_dir(ds, fam) / "runs"
    o.mkdir(parents=True, exist_ok=True)
    js = o / f"{arm}_seed{seed}.json"
    if js.exists():
        return
    t = time.time()
    fc = CFG["datasets"][ds]["families"][fam]
    K_full = int(F.art["proj_mean"].shape[-1])
    assert K_full == fc["K_full"], (K_full, fc["K_full"])
    keep = keep_ids(ds, fam, arm, seed, K_full)
    rec = fc["recipe"]
    fwd, meta = (train_dcbm if rec["kind"] == "adam_l1" else train_saga)(F, keep, seed, rec, data)
    cells, correct = evaluate(F, fwd, data)
    sev = {s: float(np.mean([cells[f"{c}_s{s}"] for c in CFG["corruptions"]])) for s in CFG["severities"]}
    np.savez_compressed(o / f"{arm}_seed{seed}.correct.npz",
                        **{k: np.packbits(v) for k, v in correct.items()}, n=len(data["test"][2]))
    js.write_text(json.dumps({"ds": ds, "family": fam, "arm": arm, "seed": seed, "K": len(keep),
                              "keep_ids": keep.tolist(), **meta, "recipe": rec,
                              "clean": cells["clean"], "corrupt_sev3": sev[CFG["headline_severity"]],
                              "corrupt_by_sev": sev, "cells": cells, "n_test": len(data["test"][2]),
                              "train_s": time.time() - t, "device": DEVICE,
                              "slurm_job": os.environ.get("SLURM_JOB_ID"),
                              "slurm_array": os.environ.get("SLURM_ARRAY_TASK_ID")}))
    print(f"[{fam}] {arm} s{seed}: K={len(keep)} clean {cells['clean']:.4f} "
          f"sev3 {sev[3]:.4f} ({time.time() - t:.0f}s)", flush=True)


def phase_deployed(ds, fam):
    """Deployed head scored with the same evaluate() -> results/<ds>/<fam>/deployed.json (+ correct.npz)."""
    F = Family(ds, FAM_KEY[fam], device="cpu")
    data = load_data(F)
    cells, correct = evaluate(F, F.logits, data)
    o = out_dir(ds, fam)
    o.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(o / "deployed.correct.npz", **{k: np.packbits(v) for k, v in correct.items()},
                        n=len(data["test"][2]))
    sev = {s: float(np.mean([cells[f"{c}_s{s}"] for c in CFG["corruptions"]])) for s in CFG["severities"]}
    (o / "deployed.json").write_text(json.dumps({"model_dir": str(F.model_dir), "clean": cells["clean"],
                                                 "corrupt_by_sev": sev, "cells": cells}))
    print(f"[deployed] {fam}: clean {cells['clean']:.4f} sev3 {sev[3]:.4f}")


def phase_train(ds, fams, shard, nshards, cells_file=None):
    if cells_file:                                       # 2026-11-19: explicit "fam arm seed" lines (ks_dense grid)
        rows = [l.split() for l in Path(cells_file).read_text().splitlines() if l.strip()]
        todo = [(f, a, int(s)) for f, a, s in rows if f in fams]
    else:
        todo = [(f, a, s) for f in fams for a, s in all_cells(ds, f)]
    todo = todo[shard::nshards]
    budget = float(os.environ.get("TIME_BUDGET_S", 1e9))
    cache = {}
    for fam, arm, seed in todo:
        if (out_dir(ds, fam) / "runs" / f"{arm}_seed{seed}.json").exists():
            continue
        if time.time() - T0 > budget:
            print("time budget reached; resubmit to continue")
            return
        if fam not in cache:
            F = Family(ds, FAM_KEY[fam], device="cpu")
            cache = {fam: (F, load_data(F))}
        run_cell(ds, fam, arm, seed, *cache[fam])
    print(f"shard {shard}/{nshards} done ({time.time() - T0:.0f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["dk", "deployed", "train"], required=True)
    p.add_argument("--ds", default="cub")
    p.add_argument("--family", nargs="*", default=["dcbm", "lfcbm", "pcbm"])
    p.add_argument("--shard", type=int, default=int(os.environ.get("SHARD_ID", 0)))
    p.add_argument("--nshards", type=int, default=int(os.environ.get("SHARD_COUNT", 1)))
    p.add_argument("--only", nargs="*", help="arm:seed list (probe)")
    p.add_argument("--cells-file", help="train only these 'fam arm seed' lines (2026-11-19, ks_dense)")
    a = p.parse_args()
    if a.phase == "dk":
        for f in a.family:
            phase_dk(a.ds, f)
            phase_deployed(a.ds, f)
    elif a.phase == "deployed":
        for f in a.family:
            phase_deployed(a.ds, f)
    elif a.only:
        for f in a.family:
            F = Family(a.ds, FAM_KEY[f], device="cpu")
            d = load_data(F)
            for x in a.only:
                arm, s = x.split(":")
                run_cell(a.ds, f, arm, int(s), F, d)
    else:
        phase_train(a.ds, a.family, a.shard, a.nshards, a.cells_file)

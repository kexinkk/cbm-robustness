#!/usr/bin/env python
"""Shift-aware ridge head on the deployed concept bank (ImageNet; DCBM / LF-CBM / PCBM-mmL).
Version 1, 2026-10-30.

Bishop (1995): input noise of variance sigma_k^2 on feature k == ridge lambda * sum_k sigma_k^2 w_k^2.
With sigma_k := d_tilde_k = d_k / median(d_k) the head is a clean-data multinomial logistic regression
with penalty lambda * sum_k d_tilde_k^2 ||W[:, k]||^2 (bias unpenalized), on the standardized
activations the deployed head reads. Arms: uniform (ones), dk, perm{0,1,2} (d_tilde permuted).

    python run.py --prep                                   # cache test cells + sev-3 pool (CPU, once)
    python run.py --family dcbm --arm deployed             # deployed head: eval + margin diagnostic
    python run.py --family dcbm --arm dk --seed 0          # lambda grid, skip-if-exists per lambda
    python run.py --family dcbm --arm dk --seed 0 --smoke 2000 --device cpu     # login-node smoke

Per fitted head: clean hold acc (val pool 10 %), sev-3 corrupted-train pool acc, full 50k test clean +
50 cells, per-image correctness (clean / sev-3 mean / all-sev mean), margin-erosion diagnostic on the
sev-3 cells. Outputs: results/<family>/<arm>/lam<i>_seed<s>.json (+ per-image .pt in DATA_DIR).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fnn
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/imagenet_pruned_valpool_refit"))

from valpool_split import split_indices  # noqa: E402
from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from cbm.families import Family  # noqa: E402
from datasets.paths import DATA_DIR  # noqa: E402

CFG = yaml.safe_load((HERE / "config.yaml").read_text())
STORE = DATA_DIR / "shift_aware_head"
CHUNK = 8192
T0 = time.time()


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def lambdas():
    g = CFG["lambda_grid"]
    return [float(x) for x in np.logspace(g["log10_min"], g["log10_max"], g["n"])]


def load_dk(fam, K) -> torch.Tensor:
    p = ROOT / CFG["dk_tables"][fam]
    rows = list(csv.DictReader(open(p)))
    assert [int(r["concept_id"]) for r in rows] == list(range(K)), f"{p}: ids != 0..{K - 1}"
    return torch.tensor([float(r["d_k"]) for r in rows], dtype=torch.float32)


def penalty(arm, dk):
    dt = dk / dk.median()
    if arm == "uniform":
        return torch.ones_like(dk)
    if arm == "dk":
        return dt ** 2
    if arm == "dk4":                      # sensitivity check: sharpened weight, median stays 1
        return dt ** 4
    perm = torch.randperm(len(dk), generator=torch.Generator().manual_seed(CFG["arms"][arm]["perm_seed"]))
    return (dt[perm]) ** 2


# --- cached features -----------------------------------------------------------------------------

def prep(smoke=0):
    """Cells z in clean-test order + seeded sev-3 corrupted-train pool. Family-independent (OpenAI z)."""
    out = STORE / f"cells_imagenet{'_smoke' if smoke else ''}.pt"
    if out.exists():
        print(f"[skip] {out}"); return out
    STORE.mkdir(parents=True, exist_ok=True)
    F = Family("imagenet", "dcbm")
    ids_te, z_te, y_te = F.clean("test")
    if smoke:
        ids_te, z_te, y_te = ids_te[:smoke], z_te[:smoke], y_te[:smoke]
    row = {i: k for k, i in enumerate(ids_te)}
    corrs = resolve_corruptions(CFG["corruption_set"])
    sevs = CFG["severities"]
    names = [f"{c}_s{s}" for c in corrs for s in sevs]
    if smoke:
        names = [f"{c}_s3" for c in corrs[:2]]
    cells = torch.empty(len(names), len(ids_te), 512)
    for j, nm in enumerate(names):
        c, s = nm.rsplit("_s", 1)
        ids, z = F.test_cell(c, int(s))
        pos = torch.tensor([row.get(i, -1) for i in ids])
        keep = pos >= 0
        assert int(keep.sum()) == len(ids_te), f"{nm}: population mismatch"
        cells[j, pos[keep]] = z[keep]
        print(f"[prep] {nm} ({time.time() - T0:.0f}s)", flush=True)
    # sev-3 corrupted-train pool (source-available selection)
    cp = CFG["corrupt_pool"]
    n_per = min(cp["n_per_corruption"], smoke // 10) if smoke else cp["n_per_corruption"]
    fit_ids, y_fit = F.fit_subset()
    g = torch.Generator().manual_seed(cp["seed"])
    pz, py, pt = [], [], []
    for ci, c in enumerate(corrs):
        ids, z, src = F.train_cell(c, CFG["select_severity"])
        assert ids == fit_ids, f"{c}: train cell order != fit subset"
        sel = torch.randperm(len(ids), generator=g)[:n_per]
        pz.append(z[sel]); py.append(y_fit[sel]); pt.append(torch.full((len(sel),), ci))
        print(f"[prep] pool {c} ({src})", flush=True)
    torch.save({"ids": ids_te, "y": y_te, "z_clean": z_te, "cell_names": names, "cells": cells,
                "pool_z": torch.cat(pz), "pool_y": torch.cat(py), "pool_tag": torch.cat(pt),
                "corruptions": corrs}, out)
    print(f"[prep] wrote {out}")
    return out


_VP = {}


def valpool(F, smoke=0):
    if "v" not in _VP:
        ids, X, y, _ = F.core.load_emb_split("imagenet", "val")
        fit, hold = split_indices(y.numpy(), CFG["valpool"]["hold_frac"], CFG["valpool"]["split_seed"])
        if smoke:
            r = np.random.default_rng(0)
            fit, hold = np.sort(r.choice(fit, smoke, replace=False)), np.sort(r.choice(hold, smoke // 4, replace=False))
        _VP["v"] = (X, y, torch.as_tensor(fit), torch.as_tensor(hold))
    return _VP["v"]


@torch.no_grad()
def std_acts(F, z, device):
    return torch.cat([F.core.std_acts_from_emb(z[i:i + CHUNK].to(device).float(), F.art)
                      for i in range(0, len(z), CHUNK)])


# --- fit -----------------------------------------------------------------------------------------

def fit_head(A, y, pen, lam, seed, device):
    fc = CFG["fit"]
    C, K = int(y.max()) + 1, A.shape[1]
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    W = (torch.randn(C, K, generator=g) * fc["init_std"]).to(device).requires_grad_(True)
    b = torch.zeros(C, device=device, requires_grad=True)
    pen = pen.to(device)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=fc["max_iter"], history_size=fc["history_size"],
                            tolerance_grad=fc["tolerance_grad"], tolerance_change=fc["tolerance_change"],
                            line_search_fn="strong_wolfe")
    n_eval = [0]

    def closure():
        opt.zero_grad()
        loss = Fnn.cross_entropy(A @ W.t() + b, y) + lam * (W.pow(2) * pen).sum()
        loss.backward()
        n_eval[0] += 1
        return loss

    t = time.time()
    opt.step(closure)
    with torch.no_grad():
        ce = float(Fnn.cross_entropy(A @ W.t() + b, y))
        loss = ce + lam * float((W.pow(2) * pen).sum())
    st = opt.state[opt._params[0]]
    gn = float(torch.cat([W.grad.flatten(), b.grad.flatten()]).abs().max())
    return W.detach(), b.detach(), {"n_iter": int(st.get("n_iter", -1)), "n_fun_eval": n_eval[0],
                                    "train_ce": ce, "loss": loss, "grad_max_abs": gn,
                                    "fit_seconds": time.time() - t,
                                    "w_sq_norm": float(W.detach().pow(2).sum())}


# --- eval ----------------------------------------------------------------------------------------

@torch.no_grad()
def acc(A, y, W, b):
    return float(((A @ W.t() + b).argmax(1) == y).float().mean())


@torch.no_grad()
def evaluate(F, cache, W, b, dec, device):
    """Accuracy on clean + all cells, per-image correctness, margin erosion on sev-3 cells."""
    y = cache["y"].to(device)
    n = len(y)
    a0 = std_acts(F, cache["z_clean"], device)
    L0 = a0 @ W.t() + b
    c_clean = (L0.argmax(1) == y)
    out = {"cells": {"clean": float(c_clean.float().mean())}}
    img = {"clean": c_clean.float().cpu(), "sev3": torch.zeros(n), "all": torch.zeros(n)}
    # competitor = clean runner-up among j != y; erosion only defined on clean-correct images
    Lm = L0.clone(); Lm[torch.arange(n), y] = -float("inf")
    comp = Lm.argmax(1)
    margin0 = L0[torch.arange(n), y] - L0[torch.arange(n), comp]
    ok = c_clean
    onehot = Fnn.one_hot(dec.to(device), 10).float()            # [K,10], decile 9 = most unstable
    er = {"m_mean": [], "m_rel_median": [], "erased_frac": [], "dec_signed": [], "dec_abs": [], "flip_check": []}
    n3 = nall = 0
    for j, nm in enumerate(cache["cell_names"]):
        a = std_acts(F, cache["cells"][j], device)
        cor = ((a @ W.t() + b).argmax(1) == y)
        out["cells"][nm] = float(cor.float().mean())
        img["all"] += cor.float().cpu(); nall += 1
        if nm.endswith("_s3"):
            img["sev3"] += cor.float().cpu(); n3 += 1
            m = torch.empty(n, device=device); ds = torch.zeros(n, 10, device=device); da = torch.zeros(n, 10, device=device)
            for i in range(0, n, CHUNK):
                sl = slice(i, i + CHUNK)
                contrib = (W[y[sl]] - W[comp[sl]]) * (a[sl] - a0[sl])  # [B,K]
                m[sl] = contrib.sum(1)
                ds[sl] = contrib @ onehot
                da[sl] = contrib.abs() @ onehot
            mo, m0 = m[ok], margin0[ok]
            er["m_mean"].append(float(mo.mean()))
            er["m_rel_median"].append(float((mo / m0).median()))
            er["erased_frac"].append(float((mo < -m0).float().mean()))
            er["dec_signed"].append((ds[ok].mean(0) / mo.mean()).cpu().tolist())
            er["dec_abs"].append((da[ok].sum(0) / da[ok].sum()).cpu().tolist())
            # exactness check: m + margin0 == corrupted (logit_y - logit_comp)
            Lc = a @ W.t() + b
            er["flip_check"].append(float(((Lc[torch.arange(n), y] - Lc[torch.arange(n), comp]) - (m + margin0)).abs().max()))
    img["sev3"] /= max(n3, 1); img["all"] /= max(nall, 1)
    s3 = [v for k, v in out["cells"].items() if k.endswith("_s3")]
    al = [v for k, v in out["cells"].items() if k != "clean"]
    out.update(clean=out["cells"]["clean"], sev3_mean=float(np.mean(s3)), all_sev_mean=float(np.mean(al)))
    out["erosion"] = {"m_mean": float(np.mean(er["m_mean"])), "m_rel_median": float(np.mean(er["m_rel_median"])),
                      "erased_frac": float(np.mean(er["erased_frac"])),
                      "decile_share_signed": np.mean(er["dec_signed"], 0).tolist(),
                      "decile_share_abs": np.mean(er["dec_abs"], 0).tolist(),
                      "unstable_decile_share_signed": float(np.mean(er["dec_signed"], 0)[9]),
                      "unstable_decile_share_abs": float(np.mean(er["dec_abs"], 0)[9]),
                      "n_clean_correct": int(ok.sum()), "flip_check_max_abs": float(max(er["flip_check"] or [0]))}
    return out, img


@torch.no_grad()
def selection_accs(F, cache, Ah, yh, W, b, device):
    hold = acc(Ah, yh, W, b)
    Ap = std_acts(F, cache["pool_z"], device)
    return {"acc_clean_hold": hold, "acc_corrupt_pool": acc(Ap, cache["pool_y"].to(device), W, b)}


# --- driver --------------------------------------------------------------------------------------

def run(fam, arm, seed, device, smoke):
    res_dir = HERE / ("results_smoke" if smoke else "results") / fam / arm
    img_dir = STORE / ("img_smoke" if smoke else "img") / fam / arm
    w_dir = STORE / ("weights_smoke" if smoke else "weights") / fam / arm
    for d in (res_dir, img_dir, w_dir):
        d.mkdir(parents=True, exist_ok=True)
    F = Family("imagenet", fam, device=device)
    K = F.art["W_g"].shape[1]
    dk = load_dk(fam, K)
    dec = torch.bucketize(dk, torch.quantile(dk, torch.linspace(0, 1, 11)[1:-1]))   # 0..9
    cache = torch.load(prep(smoke), map_location="cpu")
    X, y, fit, hold = valpool(F, smoke)
    Ah, yh = std_acts(F, X[hold], device), y[hold].to(device)
    meta = {"family": fam, "arm": arm, "seed": seed, "K": K, "model_dir": str(F.model_dir), "git_sha": git_sha(),
            "dk_table": CFG["dk_tables"][fam], "n_fit": len(fit), "n_hold": len(hold), "n_test": len(cache["y"]),
            "n_corrupt_pool": len(cache["pool_y"])}

    if arm == "deployed":
        f = res_dir / "deployed.json"
        if f.exists():
            print(f"[skip] {f}"); return
        W, b = F.art["W_g"].to(device).float(), F.art["b_g"].to(device).float()
        rec = {**meta, **selection_accs(F, cache, Ah, yh, W, b, device)}
        ev, img = evaluate(F, cache, W, b, dec, device)
        torch.save(img, img_dir / "deployed.pt")
        f.write_text(json.dumps({**rec, **ev}, indent=1)); print(f"[done] {f} sev3={ev['sev3_mean']:.4f}")
        return

    pen = penalty(arm, dk)
    todo = [(i, lam) for i, lam in enumerate(lambdas()) if not (res_dir / f"lam{i}_seed{seed}.json").exists()]
    if smoke:
        todo = todo[2::3][:2]
    if not todo:
        print("[skip] all lambdas done"); return
    Af = std_acts(F, X[fit], device); yf = y[fit].to(device)
    for i, lam in todo:
        if time.time() - T0 > CFG["fit"]["time_budget_min"] * 60:
            print(f"[budget] stopping before lam{i}; resubmit to continue", flush=True); break
        wf = w_dir / f"lam{i}_seed{seed}.pt"
        if wf.exists():
            s = torch.load(wf, map_location=device); W, b, info = s["W"], s["b"], s["info"]
        else:
            if smoke:
                CFG["fit"]["max_iter"] = 15
            W, b, info = fit_head(Af, yf, pen, lam, seed, device)
            torch.save({"W": W.cpu(), "b": b.cpu(), "info": info}, wf)
        rec = {**meta, "lambda_idx": i, "lambda": lam, "fit": info, **selection_accs(F, cache, Ah, yh, W, b, device)}
        ev, img = evaluate(F, cache, W, b, dec, device)
        torch.save(img, img_dir / f"lam{i}_seed{seed}.pt")
        (res_dir / f"lam{i}_seed{seed}.json").write_text(json.dumps({**rec, **ev}, indent=1))
        print(f"[done] {fam}/{arm} lam{i}={lam:.2e} seed{seed} it={info['n_iter']} {info['fit_seconds']:.0f}s "
              f"hold={rec['acc_clean_hold']:.4f} pool={rec['acc_corrupt_pool']:.4f} clean={ev['clean']:.4f} "
              f"sev3={ev['sev3_mean']:.4f} erased={ev['erosion']['erased_frac']:.4f} ({time.time() - T0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--family", choices=CFG["families"])
    ap.add_argument("--arm", choices=["deployed", *CFG["arms"]])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    if a.prep:
        prep(a.smoke); return
    if a.arm != "deployed":
        assert a.seed is not None and a.seed in CFG["seeds"][a.arm], f"--seed must be in {CFG['seeds'][a.arm]}"
    torch.backends.cuda.matmul.allow_tf32 = False
    run(a.family, a.arm, a.seed, a.device, a.smoke)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Stability gate on the deployed CBM: do low-d_k (stable) concepts help the deployed head?
Version 1, 2026-10-30.

    python run.py --dataset imagenet --family dcbm --arm A            # soft weighting, no fitting
    python run.py --dataset imagenet --family dcbm --arm B --variant gate        # K-param gate
                                                     --variant gate_rand   (random/permuted init)
                                                     --variant gate_const  (flat init at mean w, K params)
                                                     --variant gate_scalar (one global scale, 1 param)
                                                     --variant gate_bias   (gate + per-concept bias, 2K)
                                                     --variant loco        (B3, gate, leave-one-corruption-out)

Arm A: a' = a * w, w_k = exp(-(d_k/median d_k)/tau), a = standardized activations, head unchanged.
       tau on a log grid (config) + identity; control = same tau with d_k permuted across concepts.
       tau chosen on the corrupted sev-3 train pool (source-available) and, for contrast, on clean val.
Arm B: a' = sigmoid(g) * a (+ c for gate_bias), deployed head frozen; g0 = logit(w at the pool-selected
       tau); gate_rand starts from a seeded permutation of that w (same marginals, no d_k). Fit by CE on
       sev-3 corrupted train (n_per_corruption per type, 10 types) + equal-size clean train, Adam,
       early stop on a held-out slice.
Eval: clean + 50 cells on the full test set; sev-3 / all-severity means; paired bootstrap CI over
      test images on the sev-3-mean and clean differences vs the deployed model.
Outputs: results/<ds>_<family>/{soft_weighting.json, gate_<variant>_seed<s>.json}. Skip-if-exists.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from cbm.families import Family  # noqa: E402

CHUNK = 8192


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def load_dk(cfg, ds, fam, K) -> torch.Tensor:
    import csv
    p = ROOT / cfg["dk_tables"][ds][fam]
    with open(p) as fh:
        rows = list(csv.DictReader(fh))
    ids = [int(r["concept_id"]) for r in rows]
    assert ids == list(range(len(ids))), f"{p}: concept ids not 0..K-1"
    assert len(ids) == K, f"{p}: {len(ids)} rows vs K={K} activation columns"
    return torch.tensor([float(r["d_k"]) for r in rows], dtype=torch.float32)


def tau_grid(cfg):
    g = cfg["arm_a"]["tau_grid"]
    return [float(t) for t in np.logspace(g["log10_min"], g["log10_max"], g["n"])]


def soft_w(dk, tau):
    d = dk / dk.median()
    return torch.exp(-d / tau)


# --- data --------------------------------------------------------------------------------------

_CACHE: dict = {}


def _cached(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


def build_pool(F, cfg, seed, corrs, n_lim=0):
    """Sev-3 corrupted train rows (n_per_corruption per type over `corrs`) + equal-size clean
    train rows drawn from the same fit subset. Returns z [N,512], y [N], tag [N] (-1 clean, else corr idx)."""
    pc = cfg["pool"]
    n_per = n_lim or pc["n_per_corruption"]
    fit_ids, y_fit = F.fit_subset()
    g = torch.Generator().manual_seed(int(seed))
    zs, ys, tags = [], [], []
    all_corrs = resolve_corruptions(cfg["corruption_set"])
    for c in corrs:
        ids, z, src = _cached(("train", c), lambda: F.train_cell(c, cfg["fit_severity"]))
        assert ids == fit_ids, f"{c}: train cell order != fit subset"
        sel = torch.randperm(len(ids), generator=g)[:n_per]
        zs.append(z[sel]); ys.append(y_fit[sel]); tags.append(torch.full((len(sel),), all_corrs.index(c)))
    n_cl = sum(len(t) for t in tags)
    ids_tr, X_tr, y_tr = _cached("clean_train", lambda: F.clean("train"))
    row = {i: k for k, i in enumerate(ids_tr)}
    fit_rows = torch.tensor([row[i] for i in fit_ids])
    assert torch.equal(y_tr[fit_rows], y_fit), "clean-train labels != fit subset labels"
    sel = torch.randperm(len(fit_ids), generator=g)
    sel = sel.repeat(math.ceil(n_cl / len(sel)))[:n_cl]          # equal size (with reuse only if n_cl > pool)
    zs.append(X_tr[fit_rows[sel]]); ys.append(y_fit[sel]); tags.append(torch.full((n_cl,), -1))
    return torch.cat(zs), torch.cat(ys), torch.cat(tags)


def test_cells(F, cfg, smoke=0):
    """Yields (cell, idx into clean-test order, z). First item = clean."""
    ids_te, z_te, y_te = F.clean("test")
    if smoke:
        ids_te, z_te, y_te = ids_te[:smoke], z_te[:smoke], y_te[:smoke]
    row = {i: k for k, i in enumerate(ids_te)}
    yield "clean", torch.arange(len(ids_te)), z_te, y_te
    corrs = resolve_corruptions(cfg["corruption_set"])
    sevs = cfg["severities"] if not smoke else [3]
    for c in (corrs if not smoke else corrs[:2]):
        for s in sevs:
            ids, z = F.test_cell(c, s)
            keep = [k for k, i in enumerate(ids) if i in row]
            idx = torch.tensor([row[ids[k]] for k in keep])
            assert smoke or len(keep) == len(ids_te), f"{c}_s{s}: population mismatch"
            yield f"{c}_s{s}", idx, z[keep], y_te


# --- evaluation --------------------------------------------------------------------------------

@torch.no_grad()
def evaluate(F, cfg, variants: dict, device, smoke=0):
    """variants: name -> (w [K] or None, c [K] or None). 'stock' is added. Returns per variant
    {cells: {cell: acc}, img_clean, img_sev3, img_all} (per-image correctness means, clean-test order)."""
    variants = {"stock": (None, None), **variants}
    W, b = F.art["W_g"].to(device).float(), F.art["b_g"].to(device).float()
    V = {k: ((w.to(device) if w is not None else None), (c.to(device) if c is not None else None))
         for k, (w, c) in variants.items()}
    out = None
    n3 = nall = 0
    t0 = time.time()
    for cell, idx, z, y in test_cells(F, cfg, smoke):
        n = len(y)
        if out is None:
            out = {k: {"cells": {}, "img_clean": torch.zeros(n), "img_sev3": torch.zeros(n),
                       "img_all": torch.zeros(n)} for k in V}
        yy = y[idx].to(device)
        corr = {k: torch.zeros(len(idx), dtype=torch.bool) for k in V}
        for i in range(0, len(idx), CHUNK):
            a = F.core.std_acts_from_emb(z[i:i + CHUNK].to(device).float(), F.art)
            for k, (w, c) in V.items():
                x = a if w is None else a * w
                if c is not None:
                    x = x + c
                corr[k][i:i + CHUNK] = ((x @ W.t() + b).argmax(1) == yy[i:i + CHUNK]).cpu()
        for k in V:
            out[k]["cells"][cell] = float(corr[k].float().mean())
            cf = torch.zeros(n); cf[idx] = corr[k].float()
            if cell == "clean":
                out[k]["img_clean"] = cf
            else:
                out[k]["img_all"] += cf
                if cell.endswith("_s3"):
                    out[k]["img_sev3"] += cf
        if cell != "clean":
            nall += 1; n3 += cell.endswith("_s3")
        print(f"[eval] {cell} stock={out['stock']['cells'][cell]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    for k in out:
        out[k]["img_sev3"] /= max(n3, 1); out[k]["img_all"] /= max(nall, 1)
    return out


def summarize(res, cfg, stock):
    cells = res["cells"]
    s3 = [v for k, v in cells.items() if k.endswith("_s3")]
    al = [v for k, v in cells.items() if k != "clean"]
    g = torch.Generator().manual_seed(cfg["bootstrap"]["seed"])
    n = len(res["img_clean"])
    B = torch.randint(0, n, (cfg["bootstrap"]["n_draws"], n), generator=g)

    def ci(d):
        m = d[B].mean(1)
        return [float(m.quantile(0.025)), float(m.quantile(0.975))]
    d3 = res["img_sev3"] - stock["img_sev3"]
    dc = res["img_clean"] - stock["img_clean"]
    da = res["img_all"] - stock["img_all"]
    return {"clean": cells["clean"], "sev3_mean": float(np.mean(s3)), "all_sev_mean": float(np.mean(al)),
            "d_sev3_vs_stock": float(d3.mean()), "d_sev3_ci95": ci(d3),
            "d_all_vs_stock": float(da.mean()), "d_all_ci95": ci(da),
            "d_clean_vs_stock": float(dc.mean()), "d_clean_ci95": ci(dc),
            "cells": cells}


# --- arm A -------------------------------------------------------------------------------------

@torch.no_grad()
def pool_acc(F, z, y, ws: dict, device):
    W, b = F.art["W_g"].to(device).float(), F.art["b_g"].to(device).float()
    hit = {k: 0 for k in ws}
    for i in range(0, len(y), CHUNK):
        a = F.core.std_acts_from_emb(z[i:i + CHUNK].to(device).float(), F.art)
        yy = y[i:i + CHUNK].to(device)
        for k, w in ws.items():
            x = a if w is None else a * w.to(device)
            hit[k] += int(((x @ W.t() + b).argmax(1) == yy).sum())
    return {k: hit[k] / len(y) for k in ws}


def select_tau(F, cfg, dk, device, smoke=0):
    """tau curve on the corrupted sev-3 train pool (select_seed draw) and on clean val."""
    corrs = resolve_corruptions(cfg["corruption_set"])
    taus = tau_grid(cfg)
    ws = {"identity": None, **{f"tau={t:.4g}": soft_w(dk, t) for t in taus}}
    z, y, tag = build_pool(F, cfg, cfg["pool"]["select_seed"], corrs, n_lim=smoke)
    m = tag >= 0
    acc_pool = pool_acc(F, z[m], y[m], ws, device)
    acc_pool_clean = pool_acc(F, z[~m], y[~m], ws, device)
    _, zv, yv = F.clean("val")
    if smoke:
        zv, yv = zv[:smoke], yv[:smoke]
    acc_val = pool_acc(F, zv, yv, ws, device)
    best = lambda d: max(d, key=lambda k: (round(d[k], 6), k == "identity"))   # ties -> identity
    return {"taus": taus, "acc_corrupt_pool": acc_pool, "acc_clean_pool": acc_pool_clean,
            "acc_clean_val": acc_val, "n_corrupt_pool": int(m.sum()), "n_clean_val": len(yv),
            "best_on_corrupt_pool": best(acc_pool), "best_on_clean_val": best(acc_val)}


def w_of(key, dk):
    return torch.ones_like(dk) if key == "identity" else soft_w(dk, float(key.split("=")[1]))


def run_arm_a(F, cfg, dk, out_dir, device, smoke):
    out = out_dir / f"soft_weighting{'_smoke' if smoke else ''}.json"
    if out.exists():
        print(f"[skip] {out}"); return
    sel = select_tau(F, cfg, dk, device, smoke)
    print(f"[A] best tau on corrupted pool: {sel['best_on_corrupt_pool']}, on clean val: {sel['best_on_clean_val']}", flush=True)
    variants = {}
    for t in sel["taus"]:
        variants[f"tau={t:.4g}"] = (soft_w(dk, t), None)
        for p in range(cfg["arm_a"]["n_perm"]):
            perm = torch.randperm(len(dk), generator=torch.Generator().manual_seed(cfg["arm_a"]["perm_seed_base"] + p))
            variants[f"perm{p}_tau={t:.4g}"] = (soft_w(dk[perm], t), None)
    res = evaluate(F, cfg, variants, device, smoke)
    summ = {k: summarize(v, cfg, res["stock"]) for k, v in res.items()}
    out.write_text(json.dumps({"dataset": F.ds, "family": F.fam, "model_dir": str(F.model_dir), "K": len(dk),
                               "git_sha": git_sha(), "dk_table": cfg["dk_tables"][F.ds][F.fam],
                               "dk_median": float(dk.median()), "selection": sel, "variants": summ}, indent=1))
    print(f"[A] wrote {out}")


# --- arm B -------------------------------------------------------------------------------------

def fit_gate(F, cfg, z, y, a0, bias: bool, seed, device):
    bc = cfg["arm_b"]
    g = torch.Generator().manual_seed(int(seed))
    n = len(y)
    perm = torch.randperm(n, generator=g)
    n_ho = int(round(n * cfg["pool"]["holdout_frac"]))
    ho, tr = perm[:n_ho], perm[n_ho:]
    with torch.no_grad():
        A = torch.cat([F.core.std_acts_from_emb(z[i:i + CHUNK].to(device).float(), F.art)
                       for i in range(0, n, CHUNK)])
    y = y.to(device)
    W, b = F.art["W_g"].to(device).float(), F.art["b_g"].to(device).float()
    a = torch.nn.Parameter(a0.clone().to(device))
    c = torch.nn.Parameter(torch.zeros_like(a)) if bias else None
    opt = torch.optim.Adam([a] + ([c] if bias else []), lr=bc["lr"])

    def fwd(x):
        x = x * torch.sigmoid(a)
        if c is not None:
            x = x + c
        return x @ W.t() + b

    def ho_eval():
        with torch.no_grad():
            L = H = 0.0
            for i in range(0, n_ho, CHUNK):
                j = ho[i:i + CHUNK].to(device)
                lg = fwd(A[j])
                L += float(torch.nn.functional.cross_entropy(lg, y[j], reduction="sum"))
                H += float((lg.argmax(1) == y[j]).sum())
            return L / n_ho, H / n_ho

    best = (*ho_eval(), 0, a.detach().clone(), c.detach().clone() if bias else None)
    hist = [{"epoch": 0, "ho_loss": best[0], "ho_acc": best[1]}]
    bad = 0
    for ep in range(1, bc["max_epochs"] + 1):
        order = tr[torch.randperm(len(tr), generator=g)].to(device)
        for i in range(0, len(order), bc["batch_size"]):
            j = order[i:i + bc["batch_size"]]
            loss = torch.nn.functional.cross_entropy(fwd(A[j]), y[j])
            opt.zero_grad(); loss.backward(); opt.step()
        L, H = ho_eval()
        hist.append({"epoch": ep, "ho_loss": L, "ho_acc": H})
        print(f"[B] ep {ep} ho_loss {L:.4f} ho_acc {H:.4f}", flush=True)
        if L < best[0] - 1e-5:
            best = (L, H, ep, a.detach().clone(), c.detach().clone() if bias else None); bad = 0
        else:
            bad += 1
            if bad >= bc["patience"]:
                break
    del A
    w = torch.sigmoid(best[3]).cpu()
    return w, (best[4].cpu() if bias else None), {"best_epoch": best[2], "ho_loss": best[0], "ho_acc": best[1],
                                                 "n_pool": n, "n_holdout": n_ho, "history": hist}


def gate_stats(w, dk):
    from scipy.stats import spearmanr
    rho = float("nan") if float(w.std()) == 0 else float(spearmanr(w.numpy(), dk.numpy())[0])
    return {"w_mean": float(w.mean()), "w_min": float(w.min()), "w_q10": float(w.quantile(0.1)),
            "w_median": float(w.median()), "spearman_w_vs_dk": rho}


def run_arm_b(F, cfg, dk, out_dir, device, variant, seeds, smoke):
    sfx = "_smoke" if smoke else ""
    corrs = resolve_corruptions(cfg["corruption_set"])
    if variant == "loco":
        seeds = [cfg["arm_b"]["loco_seed"]]
    todo = [s for s in seeds if not (out_dir / f"gate_{variant}_seed{s}{sfx}.json").exists()]
    if not todo:
        print("[skip] all seeds done"); return
    sel = select_tau(F, cfg, dk, device, smoke)
    wkey = sel["best_on_corrupt_pool"]
    w0 = w_of(wkey, dk)
    eps = cfg["arm_b"]["init_clip"]
    logit = lambda w: torch.logit(w.clamp(eps, 1 - eps))
    print(f"[B] init from arm-A selection {wkey}", flush=True)
    fits, variants = {}, {}
    for s in todo:
        if variant == "loco":
            for c in corrs:
                z, y, _ = build_pool(F, cfg, s, [x for x in corrs if x != c], n_lim=smoke)
                w, cb, info = fit_gate(F, cfg, z, y, logit(w0), False, s, device)
                fits[f"loco_{c}"] = {"held_out": c, **info, **gate_stats(w, dk)}
                variants[f"loco_{c}"] = (w, None)
            continue
        z, y, _ = build_pool(F, cfg, s, corrs, n_lim=smoke)
        if variant == "gate_rand":
            p = torch.randperm(len(dk), generator=torch.Generator().manual_seed(int(s)))
            a0 = logit(w0[p])
        elif variant == "gate_const":      # K params, flat init at mean(w): no d_k, no permutation structure
            a0 = logit(torch.full_like(w0, float(w0.mean())))
        elif variant == "gate_scalar":     # 1 param: is the gain just a global activation scale?
            a0 = logit(torch.tensor([float(w0.mean())]))
        else:
            a0 = logit(w0)
        w, cb, info = fit_gate(F, cfg, z, y, a0, variant == "gate_bias", s, device)
        w = w.expand(len(dk)).clone()
        info["spearman_init_vs_dk"] = gate_stats(torch.sigmoid(a0).expand(len(dk)).clone(), dk)["spearman_w_vs_dk"]
        fits[f"seed{s}"] = {**info, **gate_stats(w, dk),
                            **({"bias_abs_mean": float(cb.abs().mean())} if cb is not None else {})}
        variants[f"seed{s}"] = (w, cb)
        del z
    res = evaluate(F, cfg, variants, device, smoke)
    base = {"dataset": F.ds, "family": F.fam, "model_dir": str(F.model_dir), "K": len(dk), "git_sha": git_sha(),
            "variant": variant, "init_from": wkey, "selection": sel, "run_config": cfg["arm_b"],
            "pool": cfg["pool"], "stock": summarize(res["stock"], cfg, res["stock"])}
    if variant == "loco":
        per = {}
        for c in corrs:
            k = f"loco_{c}"
            cells = res[k]["cells"]
            per[c] = {"held_out_cells": {f"{c}_s{v}": cells.get(f"{c}_s{v}") for v in cfg["severities"]},
                      "held_out_sev3": cells.get(f"{c}_s3"),
                      "stock_sev3": res["stock"]["cells"].get(f"{c}_s3"),
                      "clean": cells["clean"], "fit": fits[k]}
        (out_dir / f"gate_loco_seed{todo[0]}{sfx}.json").write_text(json.dumps({**base, "per_heldout": per}, indent=1))
        return
    for s in todo:
        r = {**base, "seed": s, "fit": fits[f"seed{s}"], "result": summarize(res[f"seed{s}"], cfg, res["stock"])}
        (out_dir / f"gate_{variant}_seed{s}{sfx}.json").write_text(json.dumps(r, indent=1))
        print(f"[B] wrote gate_{variant}_seed{s}{sfx}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imagenet")
    ap.add_argument("--family", required=True)
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--variant", default="gate", choices=["gate", "gate_rand", "gate_const", "gate_scalar", "gate_bias", "loco"])
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", type=int, default=0, help="N images / pool rows per corruption, 2 cells")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    torch.manual_seed(0)
    out_dir = HERE / "results" / f"{args.dataset}_{args.family}"
    out_dir.mkdir(parents=True, exist_ok=True)
    F = Family(args.dataset, args.family, device=args.device)
    K = int(F.art["W_g"].shape[1])
    dk = load_dk(cfg, args.dataset, args.family, K)
    print(f"[{args.dataset}/{args.family}] K={K} device={args.device} model={F.model_dir}", flush=True)
    t0 = time.time()
    if args.arm == "A":
        run_arm_a(F, cfg, dk, out_dir, args.device, args.smoke)
    else:
        run_arm_b(F, cfg, dk, out_dir, args.device, args.variant, args.seeds or cfg["arm_b"]["seeds"], args.smoke)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

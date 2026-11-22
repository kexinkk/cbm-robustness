#!/usr/bin/env python
"""Oracle probes on nested fit pools, ImageNet (added 2026-10-24).

    python run_probes.py            # GPU; restartable via summary_partial.json

Per pool size N (per class) and stage (z, DCBM c): λ re-selected on clean fit(N) -> 10/class val,
then O_cl (clean fit -> clean test) and, per cell, O_co (corrupted fit -> corrupted test), mean
over probe seeds. Terms per cell with the deployed DCBM head D (pool-free), as in
decomposition.terms. N = 50 is the imagenet_failure_analysis pool: its rows must reproduce
dcbm/decomp.json (checked in the summary as `check_n50`).

Output: summary.json = {pools: {N: {l2_z, l2_c, O_z_cl, O_c_cl, cells: {cell: {O_z_co, O_c_co, D_co, terms}}}}}
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from decomposition import decomposition as dec  # noqa: E402
from cbm.families import Family  # noqa: E402

FA = HERE.parent / "imagenet_failure_analysis"


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(HERE.parents[1]), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def probe_mean(Xtr, ytr, Xte, yte, C, l2, pc, dev):
    accs = [dec.probe_acc(Xtr, ytr, Xte, yte, C, l2=l2, seed=s, device=dev, max_iter=pc["max_iter"])
            for s in pc["seeds"]]
    return [float(np.mean(accs)), accs]


def pool_index(cfg, y_fit, extra_rank):
    """Row indices into [fit pool (50/class) ; extra ids] for each pool size."""
    n50 = len(y_fit)
    g = np.random.default_rng(cfg["sub25_seed"])
    sub25 = np.concatenate([g.permutation(np.flatnonzero(y_fit.numpy() == c))[:25]
                            for c in range(int(y_fit.max()) + 1)])
    base = np.arange(n50)
    out = {}
    for n in cfg["pools"]:
        if n == 25:
            out[n] = np.sort(sub25)
        elif n == 50:
            out[n] = base
        else:
            out[n] = np.concatenate([base, n50 + np.flatnonzero(extra_rank < n - 50)])
    return out


def main() -> None:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    pc = cfg["probe"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    F = Family("imagenet", cfg["family"], device=dev)
    root = Path(cfg["out_root"])

    # --- fit features: [50/class pool ; extra ids] ------------------------------------------
    fit_ids, y_fit = F.fit_subset()
    lines = [l.split("\t") for l in (HERE / "extra_ids.txt").read_text().splitlines()]
    extra_ids, extra_rank = [i for i, _ in lines], np.array([int(r) for _, r in lines])
    ids_tr, z_tr_all, y_tr_all = F.clean("train")
    row_tr = {i: k for k, i in enumerate(ids_tr)}
    all_ids = list(fit_ids) + extra_ids
    rows = [row_tr[i] for i in all_ids]
    z_cl_fit, y_all = z_tr_all[rows], y_tr_all[rows]
    assert torch.equal(y_all[:len(fit_ids)], y_fit)
    del z_tr_all
    pools = pool_index(cfg, y_fit, extra_rank)

    # --- val (λ) and test, exactly as run_failure_analysis -----------------------------------
    _, z_va, y_va = F.clean("val")
    g = torch.Generator().manual_seed(0)
    keep = torch.cat([(y_va == c).nonzero(as_tuple=True)[0][torch.randperm(int((y_va == c).sum()), generator=g)[:pc["val_per_class"]]]
                      for c in y_va.unique()])
    z_va, y_va = z_va[keep], y_va[keep]
    ids_te, z_te, y_te = F.clean("test")
    row_te = {i: k for k, i in enumerate(ids_te)}
    C = int(y_te.max()) + 1
    with torch.no_grad():
        D_cl = dec.score(F.logits(z_te), y_te)
        c_va, c_te = F.concepts(z_va).cpu(), F.concepts(z_te).cpu()
        c_cl_fit = torch.cat([F.concepts(z_cl_fit[s:s + 50_000]).cpu() for s in range(0, len(z_cl_fit), 50_000)])

    partial = HERE / "summary_partial.json"
    S = json.loads(partial.read_text()) if partial.exists() else {"pools": {}}
    t0 = time.time()
    cells = {}
    for n in cfg["pools"]:
        key = str(n)
        P = S["pools"].setdefault(key, {"n_fit": int(len(pools[n])), "cells": {}})
        idx = torch.as_tensor(pools[n])
        zf, cf, yf = z_cl_fit[idx], c_cl_fit[idx], y_all[idx]
        if "O_c_cl" not in P:
            P["l2_z"] = dec.select_l2(zf, yf, z_va, y_va, C, pc["l2_grid"], device=dev)
            P["l2_c"] = dec.select_l2(cf, yf, c_va, y_va, C, pc["l2_grid"], device=dev)
            P["O_z_cl"] = probe_mean(zf, yf, z_te, y_te, C, P["l2_z"]["l2"], pc, dev)
            P["O_c_cl"] = probe_mean(cf, yf, c_te, y_te, C, P["l2_c"]["l2"], pc, dev)
            partial.write_text(json.dumps(S, indent=1))
        print(f"[N={n}] fit {P['n_fit']} λz={P['l2_z']['l2']} λc={P['l2_c']['l2']} "
              f"O_z,cl={P['O_z_cl'][0]:.4f} O_c,cl={P['O_c_cl'][0]:.4f} D_cl={D_cl:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        for corr, sev in cfg["cells"]:
            ck = f"{corr}_s{sev}"
            if ck in P["cells"]:
                continue
            if ck not in cells:   # corrupted fit z (pool + extra) and test cell, loaded once
                tids, ztr, src = F.train_cell(corr, sev)
                assert src == "seeded" and list(tids) == list(fit_ids), (ck, src)
                ex = torch.load(root / f"{corr}_sev{sev}.pt", map_location="cpu")
                assert ex["ids"] == extra_ids, ck
                zco_fit = torch.cat([ztr, ex["clip_emb"].float()])
                ids, zte_co = F.test_cell(corr, sev)
                yco = y_te[[row_te[i] for i in ids]]
                with torch.no_grad():
                    cco_fit = torch.cat([F.concepts(zco_fit[s:s + 50_000]).cpu()
                                         for s in range(0, len(zco_fit), 50_000)])
                    cte_co = F.concepts(zte_co).cpu()
                    D_co = dec.score(F.logits(zte_co), yco)
                cells[ck] = (zco_fit, cco_fit, zte_co, cte_co, yco, D_co)
            zco_fit, cco_fit, zte_co, cte_co, yco, D_co = cells[ck]
            O_z_co = probe_mean(zco_fit[idx], yf, zte_co, yco, C, P["l2_z"]["l2"], pc, dev)
            O_c_co = probe_mean(cco_fit[idx], yf, cte_co, yco, C, P["l2_c"]["l2"], pc, dev)
            t = dec.terms(P["O_z_cl"][0], O_z_co[0], P["O_c_cl"][0], O_c_co[0], D_cl, D_co)
            P["cells"][ck] = {"O_z_co": O_z_co, "O_c_co": O_c_co, "D_co": D_co, **t}
            partial.write_text(json.dumps(S, indent=1))
            print(f"[N={n}] {ck} drop={t['drop']:.4f} enc={t['encoder_loss']:.4f} "
                  f"con={t['concept_layer_loss']:.4f} rd={t['readout_misalignment']:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    base = json.loads((FA / cfg["family"] / "decomp.json").read_text())
    p50 = S["pools"]["50"]
    S["check_n50"] = {"O_z_cl": [p50["O_z_cl"][0], base["O_z_cl"][0]],
                      "O_c_cl": [p50["O_c_cl"][0], base["O_c_cl"][0]],
                      "max_abs_diff_enc": max(abs(p50["cells"][k]["encoder_loss"] - base["cells"][k]["encoder_loss"])
                                              for k in p50["cells"])}
    S.update({"dataset": "imagenet", "family": cfg["family"], "git_sha": git_sha(), "D_cl": D_cl,
              "probe_seeds": pc["seeds"], "cells_list": [f"{c}_s{s}" for c, s in cfg["cells"]]})
    (HERE / "summary.json").write_text(json.dumps(S, indent=1))
    print(f"[done] summary.json check_n50={S['check_n50']}")


if __name__ == "__main__":
    main()

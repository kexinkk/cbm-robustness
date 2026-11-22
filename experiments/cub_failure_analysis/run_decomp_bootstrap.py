#!/usr/bin/env python
"""Test-image bootstrap CIs on the oracle-probe decomposition (CVPR experiment_plan B1, added 2026-10-27).

The probe-seed spread (<= 2e-4) is solver noise, not sampling uncertainty. Here the probes are held
fixed and the TEST images are resampled: every probe of decomp.json is refit once (probe seed 0, the
frozen λ recorded in decomp.json, same features and fit pools as run_failure_analysis.run_decomp), its
per-image output is saved, and each bootstrap draw recomputes the three terms per cell on the same
resampled image set for every stage and cell (paired). Probes are not refit per draw, so the CI covers
test-set sampling only.

    python run_decomp_bootstrap.py --exp-dir experiments/cub_failure_analysis --family dcbm --part preds   # GPU
    python run_decomp_bootstrap.py --exp-dir experiments/cub_failure_analysis --family dcbm --part boot    # CPU

Outputs:
    _shared/z_probe_preds[_<enc>].pt   per-image z-probe outputs, shared by the families on that encoder
    <family>/decomp_preds.pt           per-image concept-probe + deployed-head outputs
    <family>/decomp_boot.json          point (seed-0 probes, full test), bootstrap mean and 95 % percentile CI
                                       per severity (mean over the 10 corruptions) and over all 50 cells,
                                       for drop / encoder / concept layer / readout / readout share
Per-image output = correct (top-1 sets) or logit_0 - logit_1 (AUROC sets). Restartable per cell.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

from run_failure_analysis import ENCODER_FAMILY, IDENTITY_CONCEPT_FAMILIES, _align, git_sha  # noqa: E402
from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from decomposition import decomposition as dec  # noqa: E402
from cbm.families import Family  # noqa: E402
from references.core import fit_logistic  # noqa: E402

PROBE_SEED = 0
TERMS = ("drop", "encoder_loss", "concept_layer_loss", "readout_misalignment")


def _out(logits: torch.Tensor, y: torch.Tensor, metric: str) -> torch.Tensor:
    logits = logits.float().cpu()
    return (logits.argmax(1) == y.cpu()).float() if metric == "acc" else logits[:, 0] - logits[:, 1]


def probe_out(Xtr, ytr, Xte, yte, C, l2, dev, it, metric):
    Xtr, Xte = dec._standardize(Xtr.float(), Xte.float())
    W, b = fit_logistic(Xtr, ytr, C, l2=l2, seed=PROBE_SEED, device=dev, max_iter=it)
    return _out(Xte.to(dev) @ W.t() + b, yte, metric)


class Store:
    """{key: per-image output aligned to `ids`} on disk, saved after every cell."""

    def __init__(self, path: Path, ids: list):
        self.path = path
        self.d = torch.load(path) if path.exists() else {"ids": list(ids), "out": {}}
        assert self.d["ids"] == list(ids), f"{path}: id order changed"
        self.row = {i: k for k, i in enumerate(ids)}

    def __contains__(self, key):
        return key in self.d["out"]

    def put(self, key, cell_ids, v):
        full = torch.full((len(self.row),), float("nan"))
        full[[self.row[i] for i in cell_ids]] = v
        assert not torch.isnan(full).any(), f"{key}: cell does not cover the clean test population"
        self.d["out"][key] = full
        torch.save(self.d, self.path)


def run_preds(F: Family, cfg: dict, out_dir: Path, dev: str) -> None:
    pc = cfg["probe"]
    metric, it = pc.get("metric", "acc"), pc["max_iter"]
    D = json.loads((out_dir / "decomp.json").read_text())
    l2_z, l2_c = D["l2_z"]["l2"], D["l2_c"]["l2"]
    enc_fam = ENCODER_FAMILY.get(F.fam)
    Z = Family(F.ds, enc_fam, device=F.device, cfg=F.cfg) if enc_fam else F
    identity = F.fam in IDENTITY_CONCEPT_FAMILIES
    fit_ids, y_fit = F.fit_subset()
    ids_tr, x_tr_all, _ = F.clean("train")
    x_fit = _align(fit_ids, {i: k for k, i in enumerate(ids_tr)}, x_tr_all)
    if enc_fam:
        zids_tr, z_tr_all, _ = Z.clean("train")
        z_fit = _align(fit_ids, {i: k for k, i in enumerate(zids_tr)}, z_tr_all)
    else:
        z_fit = x_fit
    ids_te, x_te, y_te = F.clean("test")
    zids_te, z_te, _ = Z.clean("test") if enc_fam else (ids_te, x_te, None)
    assert sorted(zids_te) == sorted(ids_te), "encoder/family test population mismatch"
    z_te = _align(ids_te, {i: k for k, i in enumerate(zids_te)}, z_te)
    row_te = {i: k for k, i in enumerate(ids_te)}
    C = int(y_te.max()) + 1
    zs = Store(out_dir.parent / "_shared" / (f"z_probe_preds_{enc_fam}.pt" if enc_fam else "z_probe_preds.pt"),
               sorted(ids_te))                                     # shared: canonical (sorted) id order
    fs = Store(out_dir / "decomp_preds.pt", ids_te)
    t0 = time.time()
    if "clean" not in zs:
        zs.put("clean", ids_te, probe_out(z_fit, y_fit, z_te, y_te, C, l2_z, dev, it, metric))
    if "y" not in fs:
        fs.put("y", ids_te, y_te.float())
    with torch.no_grad():
        if "D_clean" not in fs:
            fs.put("D_clean", ids_te, _out(F.logits(x_te), y_te, metric))
        if not identity and "O_c_clean" not in fs:
            fs.put("O_c_clean", ids_te, probe_out(F.concepts(x_fit).cpu(), y_fit, F.concepts(x_te).cpu(), y_te,
                                                  C, l2_c, dev, it, metric))
    corrs = resolve_corruptions(cfg["corruption_set"])
    for c in corrs:
        for s in pc["severities"]:
            key = f"{c}_s{s}"
            if key in zs and f"D_{key}" in fs and (identity or f"O_c_{key}" in fs):
                continue
            tids, xtr_co, _ = F.train_cell(c, s)
            assert list(tids) == list(fit_ids), f"{key}: train id order mismatch"
            ids, xte_co = F.test_cell(c, s)
            y = y_te[[row_te[i] for i in ids]]
            if key not in zs:
                if enc_fam:
                    ztids, ztr_co, _ = Z.train_cell(c, s)
                    zids, zte_co = Z.test_cell(c, s)
                    assert list(ztids) == list(tids) and sorted(zids) == sorted(ids), key
                    zte_co = _align(ids, {i: k for k, i in enumerate(zids)}, zte_co)
                else:
                    ztr_co, zte_co = xtr_co, xte_co
                zs.put(key, ids, probe_out(ztr_co, y_fit, zte_co, y, C, l2_z, dev, it, metric))
            with torch.no_grad():
                fs.put(f"D_{key}", ids, _out(F.logits(xte_co), y, metric))
                if not identity:
                    ctr, cte = F.concepts(xtr_co).cpu(), F.concepts(xte_co).cpu()
            if not identity:
                fs.put(f"O_c_{key}", ids, probe_out(ctr, y_fit, cte, y, C, l2_c, dev, it, metric))
            print(f"[preds] {F.ds}/{F.fam} {key} ({time.time() - t0:.0f}s)", flush=True)


def _score_fn(metric: str):
    if metric == "acc":
        return lambda v, y, idx: float(v[idx].mean())
    from sklearn.metrics import roc_auc_score
    return lambda v, y, idx: float(roc_auc_score(y[idx] == 0, v[idx]))


def run_boot(F: Family, cfg: dict, out_dir: Path, n_boot: int, seed: int) -> None:
    pc = cfg["probe"]
    metric = pc.get("metric", "acc")
    D = json.loads((out_dir / "decomp.json").read_text())
    enc_fam = ENCODER_FAMILY.get(F.fam)
    fsd = torch.load(out_dir / "decomp_preds.pt")
    zsd = torch.load(out_dir.parent / "_shared" / (f"z_probe_preds_{enc_fam}.pt" if enc_fam else "z_probe_preds.pt"))
    ids = fsd["ids"]
    zrow = {i: k for k, i in enumerate(zsd["ids"])}
    perm = [zrow[i] for i in ids]
    zo = {k: v[perm].numpy() for k, v in zsd["out"].items()}
    fo = {k: v.numpy() for k, v in fsd["out"].items()}
    identity = F.fam in IDENTITY_CONCEPT_FAMILIES
    oc = (lambda key: zo[key]) if identity else (lambda key: fo[f"O_c_{key}"])
    y = fo["y"].astype(int)
    n = len(y)
    corrs = resolve_corruptions(cfg["corruption_set"])
    sevs = pc["severities"]
    keys = [f"{c}_s{s}" for c in corrs for s in sevs]
    score = _score_fn(metric)

    def terms_for(idx):
        z_cl, c_cl, d_cl = score(zo["clean"], y, idx), score(oc("clean"), y, idx), score(fo["D_clean"], y, idx)
        out = {}
        for key in keys:
            out[key] = dec.terms(z_cl, score(zo[key], y, idx), c_cl, score(oc(key), y, idx),
                                 d_cl, score(fo[f"D_{key}"], y, idx))
        return out

    def aggregate(cells):
        groups = {f"sev{s}": [f"{c}_s{s}" for c in corrs] for s in sevs}
        groups["all"] = keys
        agg = {}
        for g, ks in groups.items():
            a = {t: float(np.mean([cells[k][t] for k in ks])) for t in TERMS}
            a["readout_share"] = a["readout_misalignment"] / a["drop"] if a["drop"] else float("nan")
            agg[g] = a
        return agg

    point = aggregate(terms_for(np.arange(n)))
    # check: seed-0 full-test terms vs the 3-seed decomp.json (probe-seed spread is <= 2e-4)
    ref = aggregate({k: D["cells"][k] for k in keys})
    gap = max(abs(point[g][t] - ref[g][t]) for g in point for t in TERMS)
    rng = np.random.default_rng(seed)
    draws = []
    t0 = time.time()
    for b in range(n_boot):
        draws.append(aggregate(terms_for(rng.integers(0, n, n))))
        if (b + 1) % 50 == 0:
            print(f"[boot] {F.ds}/{F.fam} {b + 1}/{n_boot} ({time.time() - t0:.0f}s)", flush=True)
    res = {}
    for g in point:
        res[g] = {}
        for t in (*TERMS, "readout_share"):
            v = np.array([d[g][t] for d in draws])
            res[g][t] = {"point": point[g][t], "decomp_json": ref[g][t] if t in TERMS else
                         (ref[g]["readout_misalignment"] / ref[g]["drop"] if ref[g]["drop"] else float("nan")),
                         "boot_mean": float(np.nanmean(v)), "boot_sd": float(np.nanstd(v, ddof=1)),
                         "ci95": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]}
    (out_dir / "decomp_boot.json").write_text(json.dumps({
        "dataset": F.ds, "family": F.fam, "git_sha": git_sha(), "metric": metric, "n_test": n,
        "n_boot": n_boot, "boot_seed": seed, "probe_seed": PROBE_SEED, "resampled": "test images (paired across stages and cells); probes fixed",
        "max_abs_gap_point_vs_decomp_json": gap, "groups": res}, indent=1))
    print(f"[boot] {F.ds}/{F.fam} done; max |seed0 - decomp.json| = {gap:.2e}; "
          f"sev5 readout share {res['sev5']['readout_share']['point']:.3f} "
          f"CI {res['sev5']['readout_share']['ci95']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--part", required=True, choices=("preds", "boot"))
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    exp = Path(a.exp_dir).resolve()
    cfg = yaml.safe_load((exp / "config.yaml").read_text())
    dev = a.device if torch.cuda.is_available() else "cpu"
    F = Family(cfg["dataset"], a.family, device=dev)
    out_dir = exp / a.family
    if a.part == "preds":
        run_preds(F, cfg, out_dir, dev)
    else:
        run_boot(F, cfg, out_dir, a.n_boot, a.boot_seed)


if __name__ == "__main__":
    main()

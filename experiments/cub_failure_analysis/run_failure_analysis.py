#!/usr/bin/env python
"""CUB failure analysis on one family: output metrics and/or the oracle-probe
decomposition (added 2026-10-03, RQ1).

    python run_failure_analysis.py --family dcbm --part output     # CPU, minutes
    python run_failure_analysis.py --family dcbm --part decomp     # GPU, oracle probes

Outputs (experiments/cub_failure_analysis/<family>/):
    output.json   per-cell output metrics (51 cells) + clean reference
    preds.npz     per-image predicted class per cell (for flip / 2x2 analyses)
    scores.npz    --part scores: per-image conf / p_true / binary margin, stock + ReStd
    decomp.json   per-cell oracle accuracies + the three decomposition terms
The z-stage probes are family-independent for OpenAI-z families and are cached
in _shared/z_probe.json (computed once, reused by dcbm/lfcbm/pcbm/lp/zs).
Restartable: an existing output file is skipped unless --force.
"""
from __future__ import annotations

import argparse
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

from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from decomposition import decomposition as dec  # noqa: E402
from cbm.families import Family  # noqa: E402
from datasets.paths import DATA_DIR  # noqa: E402
from decomposition.output_metrics import cell_metrics  # noqa: E402

OPENAI_Z_FAMILIES = {"dcbm", "lfcbm", "pcbm", "lp", "zs"}
# Encoder stage for families whose input is not the OpenAI z (added 2026-10-03): CFM reads
# patch tokens of the LAION backbone through DINOiser + SAE; its encoder-stage probe uses
# that backbone's global embedding (laion_z, read by the laion_lp loaders). A negative
# concept-layer term then means the concept layer carries information beyond the global z.
ENCODER_FAMILY = {"cfm": "laion_lp", "slcbm": "lp",   # slcbm: OpenAI z (same encoder as DCBM/LF/PCBM)
                  "salfcbm": "lp"}                    # salfcbm: OpenAI CLIP ViT-B/16 tokens (2026-10-07)
# No-bottleneck reference row (CVPR experiment_plan A2, 2026-10-27): the LP concept layer is the identity on z,
# so its concept-stage probe IS the z probe (same features, same λ). Reused from _shared, not refit:
# concept-layer term = 0 by construction, readout term = what the deployed LP head loses vs its oracle.
IDENTITY_CONCEPT_FAMILIES = {"lp"}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(HERE.parents[1]), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def _align(ids, ref_row, X):
    """Rows of X reordered to follow `ids` (ref_row: id -> row in X)."""
    return X[[ref_row[i] for i in ids]]


def run_output(F: Family, cfg: dict, out_dir: Path) -> None:
    corrs = resolve_corruptions(cfg["corruption_set"])
    ids_te, z_te, y_te = F.clean("test")
    row = {i: k for k, i in enumerate(ids_te)}
    with torch.no_grad():
        lg = F.logits(z_te).cpu()
    clean_pred = lg.argmax(1)
    clean_correct = clean_pred == y_te
    res = {"clean": cell_metrics(lg, y_te, with_auc=cfg["output"]["with_auc"])}
    preds = {"clean": clean_pred.numpy().astype(np.int16), "ids": np.array(ids_te)}
    for c in corrs:
        for s in cfg["severities"]:
            ids, z = F.test_cell(c, s)
            assert sorted(ids) == sorted(ids_te), f"{c}_s{s}: test population mismatch"
            idx = [row[i] for i in ids]
            with torch.no_grad():
                lg = F.logits(z).cpu()
                lg_rs = F.logits_restd(z).cpu()
            y = y_te[idx]
            m = cell_metrics(lg, y, clean_pred[idx], clean_correct[idx], with_auc=cfg["output"]["with_auc"])
            m["restd_acc"] = float((lg_rs.argmax(1) == y).float().mean())
            res[f"{c}_s{s}"] = m
            p = np.empty(len(ids_te), dtype=np.int16)
            p[idx] = lg.argmax(1).numpy()
            preds[f"{c}_s{s}"] = p
            print(f"[out] {c}_s{s} acc={m['acc']:.4f} ece={m['ece']:.3f} flip={m['flip_rate']:.3f}", flush=True)
    summ = {"dataset": F.ds, "family": F.fam, "model_dir": str(F.model_dir), "git_sha": git_sha(),
            "clean_reference": "clean z from the CLIP-crop embedding cache (not the cell pipeline's "
                               "256/224 pre-crop; severity-0 control pending)",
            "cells": res}
    (out_dir / "output.json").write_text(json.dumps(summ, indent=1))
    np.savez_compressed(out_dir / "preds.npz", **preds)


def run_scores(F: Family, cfg: dict, out_dir: Path) -> None:
    """Per-image scores for paired bootstrap CIs and calibration (added 2026-10-24, RQ1 R1-1/R1-2).

    scores.npz, rows in clean-test order: ids, y, and per cell (clean + 50) and arm (stock;
    restd on corrupted cells): pred_<arm>_<cell> (int16), conf_<arm>_<cell> (max softmax),
    ptrue_<arm>_<cell> (softmax of the true class), and margin_<arm>_<cell> (logit 1 - logit 0)
    for binary heads. output.json is not touched."""
    corrs = resolve_corruptions(cfg["corruption_set"])
    ids_te, z_te, y_te = F.clean("test")
    row = {i: k for k, i in enumerate(ids_te)}
    n = len(ids_te)
    out = {"ids": np.array(ids_te), "y": y_te.numpy().astype(np.int16)}

    def put(arm, cell, lg, idx):
        lg = lg.float().cpu()
        p = torch.softmax(lg, 1)
        y = y_te[idx]
        cols = {"pred": (np.int16, lg.argmax(1)), "conf": (np.float32, p.max(1).values),
                "ptrue": (np.float32, p[torch.arange(len(idx)), y])}
        if lg.shape[1] == 2:
            cols["margin"] = (np.float32, lg[:, 1] - lg[:, 0])
        for k, (dt, v) in cols.items():
            a = np.zeros(n, dtype=dt)
            a[idx] = v.numpy()
            out[f"{k}_{arm}_{cell}"] = a

    with torch.no_grad():
        put("stock", "clean", F.logits(z_te), list(range(n)))
        for c in corrs:
            for s in cfg["severities"]:
                ids, z = F.test_cell(c, s)
                assert sorted(ids) == sorted(ids_te), f"{c}_s{s}: test population mismatch"
                idx = [row[i] for i in ids]
                put("stock", f"{c}_s{s}", F.logits(z), idx)
                put("restd", f"{c}_s{s}", F.logits_restd(z), idx)
    out["meta"] = np.array(json.dumps({"dataset": F.ds, "family": F.fam, "model_dir": str(F.model_dir),
                                       "git_sha": git_sha(), "n": n, "n_classes": int(y_te.max()) + 1}))
    np.savez_compressed(out_dir / "scores.npz", **out)
    acc = (out["pred_stock_clean"] == out["y"]).mean()
    print(f"[scores] {F.ds} {F.fam} clean acc {acc:.4f}, {len(out) - 3} arrays", flush=True)


def _probe_mean(Xtr, ytr, Xte, yte, C, l2, seeds, dev, it, metric="acc"):
    accs = [dec.probe_acc(Xtr, ytr, Xte, yte, C, l2=l2, seed=s, device=dev, max_iter=it, metric=metric)
            for s in seeds]
    return float(np.mean(accs)), accs


def _probe_mean_mlp(Xtr, ytr, Xte, yte, C, hp, seeds, dev, metric="acc"):
    accs = [dec.probe_acc_mlp(Xtr, ytr, Xte, yte, C, hp=hp, seed=s, device=dev, metric=metric) for s in seeds]
    return float(np.mean(accs)), accs


def run_decomp(F: Family, cfg: dict, out_dir: Path, dev: str, probe: str = "linear") -> None:
    """probe="mlp" (RQ1 R1-4, 2026-10-25): same protocol with a 2-layer MLP probe on the
    probe.mlp cell subset -> decomp_mlp.json, z probes in _shared/z_probe_mlp*.json; the linear
    outputs are not touched. D_co / drop are checked against decomp.json."""
    pc = cfg["probe"]
    metric = pc.get("metric", "acc")   # "auroc" for the binary skin sets (2026-10-07)
    corrs = resolve_corruptions(cfg["corruption_set"])
    mlp = probe == "mlp"
    tag = "_mlp" if mlp else ""
    if mlp:
        mc = pc["mlp"]
        cell_list = [(c, int(s)) for c, s in mc["cells"]]
        select = lambda X, y, Xv, yv: dec.select_mlp(X, y, Xv, yv, C, mc, device=dev, metric=metric)
        fit = lambda X, y, Xt, yt, sel: _probe_mean_mlp(X, y, Xt, yt, C, sel["hp"], pc["seeds"], dev, metric)
    else:
        cell_list = [(c, s) for c in corrs for s in pc["severities"]]
        select = lambda X, y, Xv, yv: dec.select_l2(X, y, Xv, yv, C, pc["l2_grid"], device=dev, metric=metric)
        fit = lambda X, y, Xt, yt, sel: _probe_mean(X, y, Xt, yt, C, sel["l2"], pc["seeds"], dev, pc["max_iter"], metric)
    enc_fam = ENCODER_FAMILY.get(F.fam)
    Z = Family(F.ds, enc_fam, device=F.device, cfg=F.cfg) if enc_fam else F   # encoder-stage features
    fit_ids, y_fit = F.fit_subset()
    ids_tr, x_tr_all, _ = F.clean("train")
    x_fit = _align(fit_ids, {i: k for k, i in enumerate(ids_tr)}, x_tr_all)   # family input
    if enc_fam:
        zids_tr, z_tr_all, _ = Z.clean("train")
        z_fit = _align(fit_ids, {i: k for k, i in enumerate(zids_tr)}, z_tr_all)  # encoder features
    else:
        z_fit = x_fit
    ids_va, x_va, y_va = F.clean("val")
    zids_va, z_va, _ = Z.clean("val") if enc_fam else (ids_va, x_va, None)
    # feature families can list the same images in another order (SALF skin, 2026-10-11): align z to the family
    assert sorted(zids_va) == sorted(ids_va), "encoder/family val population mismatch"
    z_va = _align(ids_va, {i: k for k, i in enumerate(zids_va)}, z_va)
    nva = pc.get("val_per_class")                      # ImageNet: stratified val subset for λ
    if nva:
        g = torch.Generator().manual_seed(0)
        keep = torch.cat([(y_va == c).nonzero(as_tuple=True)[0][torch.randperm(int((y_va == c).sum()), generator=g)[:nva]]
                          for c in y_va.unique()])
        z_va, x_va, y_va = z_va[keep], x_va[keep], y_va[keep]
    ids_te, x_te, y_te = F.clean("test")
    zids_te, z_te, _ = Z.clean("test") if enc_fam else (ids_te, x_te, None)
    # feature families can list the same images in another order (SALF skin, 2026-10-11): align z to the family
    assert sorted(zids_te) == sorted(ids_te), "encoder/family test population mismatch"
    z_te = _align(ids_te, {i: k for k, i in enumerate(zids_te)}, z_te)
    row_te = {i: k for k, i in enumerate(ids_te)}
    C = int(y_te.max()) + 1
    t0 = time.time()

    shared = out_dir.parent / "_shared" / (f"z_probe{tag}_{enc_fam}.json" if enc_fam else f"z_probe{tag}.json")
    use_shared = F.fam in OPENAI_Z_FAMILIES or enc_fam is not None
    zc = json.loads(shared.read_text()) if (use_shared and shared.exists()) else {}
    identity = F.fam in IDENTITY_CONCEPT_FAMILIES and not mlp

    with torch.no_grad():
        c_fit, c_va, c_te = F.concepts(x_fit).cpu(), F.concepts(x_va).cpu(), F.concepts(x_te).cpu()
        D_cl = dec.score(F.logits(x_te), y_te, metric)

    # λ per stage on clean fit→val, frozen for all cells
    if "l2" not in zc:
        zc["l2"] = select(z_fit, y_fit, z_va, y_va)
        if use_shared:                                        # selection is the slow part of the MLP run
            shared.parent.mkdir(exist_ok=True)
            shared.write_text(json.dumps(zc, indent=1))
    partial_p = out_dir / f"decomp{tag}_partial.json"         # per-cell restart state
    part = json.loads(partial_p.read_text()) if partial_p.exists() else {}
    sel_c = part.get("l2_c") or (zc["l2"] if identity else select(c_fit, y_fit, c_va, y_va))
    part["l2_c"] = sel_c
    partial_p.write_text(json.dumps(part, indent=1))
    if "clean" not in zc:
        zc["clean"] = fit(z_fit, y_fit, z_te, y_te, zc["l2"])
    O_c_cl = part.get("O_c_cl") or (zc["clean"] if identity else fit(c_fit, y_fit, c_te, y_te, sel_c))
    part.update({"l2_c": sel_c, "O_c_cl": O_c_cl, "cells": part.get("cells", {})})
    partial_p.write_text(json.dumps(part, indent=1))
    hpz, hpc = (zc["l2"]["hp"], sel_c["hp"]) if mlp else (zc["l2"]["l2"], sel_c["l2"])
    print(f"[decomp{tag}] z: {hpz} c: {hpc} O_z,cl={zc['clean'][0]:.4f} O_c,cl={O_c_cl[0]:.4f} "
          f"D_cl={D_cl:.4f} ({time.time()-t0:.0f}s)", flush=True)

    cells = part["cells"]
    for c, s in cell_list:
        key = f"{c}_s{s}"
        if key in cells:
            continue
        tids, xtr_co, src = F.train_cell(c, s)
        assert list(tids) == list(fit_ids), f"{key}: train id order mismatch"
        ids, xte_co = F.test_cell(c, s)
        if enc_fam:
            ztids, ztr_co, _ = Z.train_cell(c, s)
            zids, zte_co = Z.test_cell(c, s)
            assert list(ztids) == list(tids), f"{key}: encoder train id order"
            # corrupted test cells can list the same images in a different order
            # (SL-CBM: alphabetical; OpenAI z: class order) -> reorder z to the family's ids
            assert sorted(zids) == sorted(ids), f"{key}: encoder test population mismatch"
            zte_co = _align(ids, {i: k for k, i in enumerate(zids)}, zte_co)
        else:
            ztr_co, zte_co = xtr_co, xte_co
        y = y_te[[row_te[i] for i in ids]]
        if key not in zc:
            zc[key] = fit(ztr_co, y_fit, zte_co, y, zc["l2"])
        with torch.no_grad():
            ctr, cte = F.concepts(xtr_co).cpu(), F.concepts(xte_co).cpu()
            D_co = dec.score(F.logits(xte_co), y, metric)
        O_c_co = zc[key] if identity else fit(ctr, y_fit, cte, y, sel_c)
        t = dec.terms(zc["clean"][0], zc[key][0], O_c_cl[0], O_c_co[0], D_cl, D_co)
        cells[key] = {"O_z_co": zc[key], "O_c_co": O_c_co, "D_co": D_co, "train_source": src, **t}
        print(f"[decomp{tag}] {key} drop={t['drop']:.3f} enc={t['encoder_loss']:.3f} "
              f"con={t['concept_layer_loss']:.3f} rd={t['readout_misalignment']:.3f} "
              f"({src}, {time.time()-t0:.0f}s)", flush=True)
        if use_shared:
            shared.parent.mkdir(exist_ok=True)
            shared.write_text(json.dumps(zc, indent=1))
        partial_p.write_text(json.dumps(part, indent=1))
    summ = {"dataset": F.ds, "family": F.fam, "git_sha": git_sha(), "n_fit": len(fit_ids),
            "l2_z": zc["l2"], "l2_c": sel_c, "O_z_cl": zc["clean"], "O_c_cl": O_c_cl, "D_cl": D_cl,
            "probe_seeds": pc["seeds"], "metric": metric, "cells": cells,
            **({"concept_probe": "identity: z probe reused (IDENTITY_CONCEPT_FAMILIES)"} if identity else {})}
    if mlp:
        lin = json.loads((out_dir / "decomp.json").read_text())
        # D is the deployed head, identical by construction; GPU near-ties allow tiny differences
        # (ImageNet scores pass: <= 2 / 50 000 predictions), so check to 5e-4, record the gap
        summ["D_cl_gap_vs_linear"] = D_cl - lin["D_cl"]
        assert abs(summ["D_cl_gap_vs_linear"]) < 5e-4, summ["D_cl_gap_vs_linear"]
        summ["probe"] = {"type": "mlp", "hidden": mc["hidden"], "lr": mc["lr"], "batch": mc.get("batch"), "grid": "v2 (dropout)",
                         "z": zc["l2"]["hp"], "c": sel_c["hp"], "seeds": pc["seeds"]}
        summ["linear_O_z_cl"], summ["linear_O_c_cl"] = lin["O_z_cl"][0], lin["O_c_cl"][0]
        for key, rec in cells.items():
            L = lin["cells"][key]
            assert abs(rec["D_co"] - L["D_co"]) < 5e-4, (key, rec["D_co"], L["D_co"])
            rec["delta_vs_linear"] = {"encoder": rec["encoder_loss"] - L["encoder_loss"],
                                      "concept_layer": rec["concept_layer_loss"] - L["concept_layer_loss"],
                                      "readout": rec["readout_misalignment"] - L["readout_misalignment"],
                                      "O_z_co": rec["O_z_co"][0] - L["O_z_co"][0],
                                      "O_c_co": rec["O_c_co"][0] - L["O_c_co"][0],
                                      "D_co": rec["D_co"] - L["D_co"]}
    (out_dir / f"decomp{tag}.json").write_text(json.dumps(summ, indent=1))


STAGE_P_ROOT = DATA_DIR / "stage_p"   # local-family stage input p (extractors with STAGE_P=1, 2026-10-13)
STAGE_M_ROOT = DATA_DIR / "stage_m"   # CFM mean-pooled SAE codes m (extractor with STAGE_M=1, 2026-10-14)


class StageP:
    """Encoder-stage features p of a spatially grounded family: the mean-pooled tokens its concept
    layer reads (SL-CBM [mean patch, z]; SALF-CBM grid mean of [patch ; CLS]; CFM mean DINOiser
    features). Same file layout and pixels as the family's own cells, key "p"."""
    def __init__(self, fam: str, ds: str):
        from cbm.feature_family import make_loaders
        self.ds = ds
        self._load, self._cell = make_loaders("p", STAGE_P_ROOT / fam)

    def clean(self, split: str):
        ids, X, y, _ = self._load(self.ds, split)
        return list(ids), X.float(), y

    def train_cell(self, corr: str, sev: int):
        ids, X = self._cell(self.ds, "train", corr, sev)
        return list(ids), X.float(), "stage_p"

    def test_cell(self, corr: str, sev: int):
        ids, X = self._cell(self.ds, "test", corr, sev)
        return list(ids), X.float()


def run_decomp_p(F: Family, cfg: dict, out_dir: Path, dev: str) -> None:
    """Local-family decomposition with p (not the global z) as the encoder stage (2026-10-13).
    O_c and D are taken from the family's decomp.json (identical concept / readout inputs); only the
    O_p probes are fit, with the same protocol (λ on clean fit→val, frozen; probe seeds; AUROC on skin)."""
    base = json.loads((out_dir / "decomp.json").read_text())
    pc = cfg["probe"]
    metric = pc.get("metric", "acc")
    Z = StageP(F.fam, F.ds)
    fit_ids, y_fit = F.fit_subset()
    pids_tr, p_tr_all, _ = Z.clean("train")
    p_fit = _align(fit_ids, {i: k for k, i in enumerate(pids_tr)}, p_tr_all)
    ids_va, _, y_va = F.clean("val")
    pids_va, p_va, _ = Z.clean("val")
    assert sorted(pids_va) == sorted(ids_va), "stage-p/family val population mismatch"
    p_va = _align(ids_va, {i: k for k, i in enumerate(pids_va)}, p_va)
    nva = pc.get("val_per_class")
    if nva:
        g = torch.Generator().manual_seed(0)
        keep = torch.cat([(y_va == c).nonzero(as_tuple=True)[0][torch.randperm(int((y_va == c).sum()), generator=g)[:nva]]
                          for c in y_va.unique()])
        p_va, y_va = p_va[keep], y_va[keep]
    ids_te, _, y_te = F.clean("test")
    pids_te, p_te, _ = Z.clean("test")
    assert sorted(pids_te) == sorted(ids_te), "stage-p/family test population mismatch"
    p_te = _align(ids_te, {i: k for k, i in enumerate(pids_te)}, p_te)
    row_te = {i: k for k, i in enumerate(ids_te)}
    C = int(y_te.max()) + 1
    partial_p = out_dir / "decomp_p_partial.json"
    part = json.loads(partial_p.read_text()) if partial_p.exists() else {}
    if "l2_p" not in part:
        part["l2_p"] = dec.select_l2(p_fit, y_fit, p_va, y_va, C, pc["l2_grid"], device=dev, metric=metric)
    l2p = part["l2_p"]["l2"]
    if "O_p_cl" not in part:
        part["O_p_cl"] = _probe_mean(p_fit, y_fit, p_te, y_te, C, l2p, pc["seeds"], dev, pc["max_iter"], metric)
    part.setdefault("cells", {})
    partial_p.write_text(json.dumps(part, indent=1))
    O_c_cl, D_cl = base["O_c_cl"][0], base["D_cl"]
    print(f"[decomp-p] λp={l2p} O_p,cl={part['O_p_cl'][0]:.4f} (O_z,cl={base['O_z_cl'][0]:.4f}) "
          f"O_c,cl={O_c_cl:.4f} D_cl={D_cl:.4f} p dim={p_fit.shape[1]}", flush=True)
    cells = part["cells"]
    for key, b in base["cells"].items():
        if key in cells:
            continue
        c, s = key.rsplit("_s", 1)
        tids, ptr_co, _ = Z.train_cell(c, int(s))
        assert list(tids) == list(fit_ids), f"{key}: stage-p train id order mismatch"
        ids, pte_co = Z.test_cell(c, int(s))
        y = y_te[[row_te[i] for i in ids]]
        O_p_co = _probe_mean(ptr_co, y_fit, pte_co, y, C, l2p, pc["seeds"], dev, pc["max_iter"], metric)
        t = dec.terms(part["O_p_cl"][0], O_p_co[0], O_c_cl, b["O_c_co"][0], D_cl, b["D_co"])
        assert abs(t["drop"] - b["drop"]) < 1e-9, f"{key}: drop differs from decomp.json"
        cells[key] = {"O_p_co": O_p_co, "O_z_co": b["O_z_co"], "O_c_co": b["O_c_co"], "D_co": b["D_co"], **t}
        print(f"[decomp-p] {key} drop={t['drop']:.3f} enc_p={t['encoder_loss']:.3f} "
              f"con={t['concept_layer_loss']:.3f} rd={t['readout_misalignment']:.3f}", flush=True)
        partial_p.write_text(json.dumps(part, indent=1))
    summ = {"dataset": F.ds, "family": F.fam, "git_sha": git_sha(), "encoder_stage": "p (stage_p tree)",
            "n_fit": len(fit_ids), "p_dim": int(p_fit.shape[1]), "l2_p": part["l2_p"], "O_p_cl": part["O_p_cl"],
            "O_z_cl": base["O_z_cl"], "O_c_cl": base["O_c_cl"], "D_cl": D_cl, "probe_seeds": pc["seeds"],
            "metric": metric, "source_decomp": "decomp.json (O_c, D, O_z reused)", "cells": cells}
    (out_dir / "decomp_p.json").write_text(json.dumps(summ, indent=1))


class StageM(StageP):
    """Mean-pooled concept maps m of SALF-CBM / SL-CBM (2026-10-14). Their map step is linear per
    location, so mean pooling commutes with it and m is computed exactly from the cached p:
    SALF-CBM m = W_c p (1x1 conv, no bias); SL-CBM m = token_projection(mean patch tokens), i.e.
    W p[:, :768] + b (concept_softmax is off in the deployed model). The family's own pooling
    (softmax / cross-attention) then gives c."""
    def __init__(self, F: Family):
        super().__init__(F.fam, F.ds)
        if F.fam == "salfcbm":
            self.W = torch.load(F.model_dir / "W_c.pt", map_location="cpu").float()
            self.b, self.n_in = None, self.W.shape[1]
        elif F.fam == "slcbm":
            seed = F.model_dir.name.removeprefix("model_seed")
            sd = torch.load(F.model_dir.parent / f"seed{seed}_paper" / "trainable_weights.pt", map_location="cpu")
            self.W, self.b = sd["token_projection.weight"].float(), sd["token_projection.bias"].float()
            self.n_in = self.W.shape[1]                          # 768: the mean-token part of p
        elif F.fam == "cfm":   # SAE is nonlinear: m read from its own extraction, not derived from p
            from cbm.feature_family import make_loaders
            self._load, self._cell = make_loaders("m", STAGE_M_ROOT / "cfm")
            self.W = None
        else:
            raise ValueError(F.fam)

    def _m(self, X):
        if self.W is None:
            return X
        m = X[:, :self.n_in] @ self.W.t()
        return m if self.b is None else m + self.b

    def clean(self, split):
        ids, X, y = super().clean(split)
        return ids, self._m(X), y

    def train_cell(self, corr, sev):
        ids, X, src = super().train_cell(corr, sev)
        return ids, self._m(X), "stage_m"

    def test_cell(self, corr, sev):
        ids, X = super().test_cell(corr, sev)
        return ids, self._m(X)


def run_decomp_pm(F: Family, cfg: dict, out_dir: Path, dev: str) -> None:
    """Four-term split for SALF-CBM / SL-CBM (2026-10-14): encoder (p) + projection (p -> m, the
    linear map onto K concepts) + pooling (m -> c, the family's spatial pooling vs a plain mean) +
    readout. O_p from decomp_p.json, O_c / D from decomp.json; only the O_m probes are fit."""
    base = json.loads((out_dir / "decomp.json").read_text())
    bp = json.loads((out_dir / "decomp_p.json").read_text())
    pc = cfg["probe"]
    metric = pc.get("metric", "acc")
    M = StageM(F)
    fit_ids, y_fit = F.fit_subset()
    mids_tr, m_tr_all, _ = M.clean("train")
    m_fit = _align(fit_ids, {i: k for k, i in enumerate(mids_tr)}, m_tr_all)
    ids_va, _, y_va = F.clean("val")
    mids_va, m_va, _ = M.clean("val")
    m_va = _align(ids_va, {i: k for k, i in enumerate(mids_va)}, m_va)
    nva = pc.get("val_per_class")                      # ImageNet: same stratified val subset for λ as decomp / decomp_p
    if nva:
        g = torch.Generator().manual_seed(0)
        keep = torch.cat([(y_va == c).nonzero(as_tuple=True)[0][torch.randperm(int((y_va == c).sum()), generator=g)[:nva]]
                          for c in y_va.unique()])
        m_va, y_va = m_va[keep], y_va[keep]
    ids_te, _, y_te = F.clean("test")
    mids_te, m_te, _ = M.clean("test")
    m_te = _align(ids_te, {i: k for k, i in enumerate(mids_te)}, m_te)
    row_te = {i: k for k, i in enumerate(ids_te)}
    C = int(y_te.max()) + 1
    partial_p = out_dir / "decomp_pm_partial.json"
    part = json.loads(partial_p.read_text()) if partial_p.exists() else {}
    if "l2_m" not in part:
        part["l2_m"] = dec.select_l2(m_fit, y_fit, m_va, y_va, C, pc["l2_grid"], device=dev, metric=metric)
    l2m = part["l2_m"]["l2"]
    if "O_m_cl" not in part:
        part["O_m_cl"] = _probe_mean(m_fit, y_fit, m_te, y_te, C, l2m, pc["seeds"], dev, pc["max_iter"], metric)
    part.setdefault("cells", {})
    partial_p.write_text(json.dumps(part, indent=1))
    Op_cl, Om_cl, Oc_cl, D_cl = bp["O_p_cl"][0], part["O_m_cl"][0], base["O_c_cl"][0], base["D_cl"]
    print(f"[decomp-pm] λm={l2m} O_p,cl={Op_cl:.4f} O_m,cl={Om_cl:.4f} O_c,cl={Oc_cl:.4f} D_cl={D_cl:.4f} "
          f"m dim={m_fit.shape[1]}", flush=True)
    cells = part["cells"]
    for key, b in base["cells"].items():
        if key in cells:
            continue
        c, s = key.rsplit("_s", 1)
        tids, mtr_co, _ = M.train_cell(c, int(s))
        assert list(tids) == list(fit_ids), f"{key}: stage-m train id order mismatch"
        ids, mte_co = M.test_cell(c, int(s))
        y = y_te[[row_te[i] for i in ids]]
        Om_co = _probe_mean(mtr_co, y_fit, mte_co, y, C, l2m, pc["seeds"], dev, pc["max_iter"], metric)[0]
        Op_co, Oc_co, D_co = bp["cells"][key]["O_p_co"][0], b["O_c_co"][0], b["D_co"]
        t = {"drop": D_cl - D_co, "encoder_loss": Op_cl - Op_co,
             "projection_loss": (Op_co - Om_co) - (Op_cl - Om_cl),
             "pooling_loss": (Om_co - Oc_co) - (Om_cl - Oc_cl),
             "readout_misalignment": (Oc_co - D_co) - (Oc_cl - D_cl)}
        assert abs(t["encoder_loss"] + t["projection_loss"] + t["pooling_loss"] + t["readout_misalignment"] - t["drop"]) < 1e-9
        assert abs(t["projection_loss"] + t["pooling_loss"] - bp["cells"][key]["concept_layer_loss"]) < 1e-9
        cells[key] = {"O_m_co": Om_co, **t}
        print(f"[decomp-pm] {key} drop={t['drop']:.3f} enc={t['encoder_loss']:.3f} proj={t['projection_loss']:.3f} "
              f"pool={t['pooling_loss']:.3f} rd={t['readout_misalignment']:.3f}", flush=True)
        partial_p.write_text(json.dumps(part, indent=1))
    summ = {"dataset": F.ds, "family": F.fam, "git_sha": git_sha(),
            "stages": "p (pooled tokens) -> m (mean-pooled concept maps, exact linear map of p) -> c -> D",
            "m_dim": int(m_fit.shape[1]), "l2_m": part["l2_m"], "O_p_cl": bp["O_p_cl"], "O_m_cl": part["O_m_cl"],
            "O_c_cl": base["O_c_cl"], "D_cl": D_cl, "probe_seeds": pc["seeds"], "metric": metric,
            "source": "decomp_p.json (O_p) + decomp.json (O_c, D)", "cells": cells}
    (out_dir / "decomp_pm.json").write_text(json.dumps(summ, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--part", required=True, choices=("output", "decomp", "scores"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--bank", default=None,
                    help="override the family's model dir (e.g. model_cav, model_mmL); outputs go to "
                         "<family>_<bank> so they never mix with the config's deployed model")
    ap.add_argument("--encoder-stage", default="z", choices=("z", "p", "pm"),
                    help="p: local families, encoder stage = pooled tokens their concept layer reads -> decomp_p.json")
    ap.add_argument("--probe", default="linear", choices=("linear", "mlp"),
                    help="mlp: R1-4 linearity check on probe.mlp.cells -> decomp_mlp.json (global z stage only)")
    ap.add_argument("--exp-dir", default=str(HERE),
                    help="experiment dir holding config.yaml + outputs (e.g. experiments/imagenet_failure_analysis)")
    args = ap.parse_args()
    exp = Path(args.exp_dir).resolve()
    cfg = yaml.safe_load((exp / "config.yaml").read_text())
    dev = args.device if torch.cuda.is_available() else "cpu"
    out_dir = exp / (args.family if not args.bank else f"{args.family}_{args.bank.removeprefix('model_')}")
    out_dir.mkdir(exist_ok=True)
    target = out_dir / ("output.json" if args.part == "output" else "scores.npz" if args.part == "scores" else
                        {"p": "decomp_p.json", "pm": "decomp_pm.json"}.get(args.encoder_stage,
                                                                          f"decomp{'_mlp' if args.probe == 'mlp' else ''}.json"))
    assert args.probe == "linear" or (args.part == "decomp" and args.encoder_stage == "z"), "--probe mlp: z-stage decomp only"
    if target.exists() and not args.force:
        print(f"[skip] {target} exists")
        return
    F = Family(cfg["dataset"], args.family, device=dev, bank=args.bank)
    if args.part == "output":
        run_output(F, cfg, out_dir)
    elif args.part == "scores":
        run_scores(F, cfg, out_dir)
    elif args.encoder_stage == "pm":
        run_decomp_pm(F, cfg, out_dir, dev)
    elif args.encoder_stage == "p":
        assert F.fam in ENCODER_FAMILY, "--encoder-stage p is for the spatially grounded families"
        run_decomp_p(F, cfg, out_dir, dev)
    else:
        run_decomp(F, cfg, out_dir, dev, probe=args.probe)
    print(f"[done] {target}")


if __name__ == "__main__":
    main()

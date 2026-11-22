#!/usr/bin/env python
"""CFM + LAION-CLIP ZS/LP heads and clean/corrupted eval (, option (a)).

Families (features from data/cfm_features/<ds>/, pixel-identical to the
OpenAI-z cells):
  cfm       — cfm_max (8192-d dense-max SAE concepts) → scaler → logistic head.
              ImageNet: the released CFM probe (gate 78.1), scaler folded in:
              W' = W·diag(σ), b' = W·μ  (logits unchanged, asserted).
  laion_lp  — laion_z (512-d) → scaler → logistic head.
  laion_zs  — laion_z with LAION text features (laion_text.pt) as a linear head
              on standardized z (argmax-identical to cosine ZS, asserted).
Fitted heads: λ on val (AUC for binary), seeds {0,1,2}, full-batch L-BFGS —
the zs_lp_baseline protocol. Saved in lp-core schema → <ds>/<family>/model_seed<s>
(laion_zs: <ds>/laion_zs/zs_head), which the xfamily harness loads for LPR/CR/ReStd.

    python experiments/cfm_baseline/run_cfm_heads.py --dataset cub --family cfm
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "zs_lp_baseline"))

from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from cbm.feature_family import FEAT_ROOT  # noqa: E402
from run_zs_lp import _git_sha, metrics, stratified_idx  # noqa: E402

CORE = {"cfm": "cfm_fam", "laion_lp": "laion_fam", "laion_zs": "laion_fam"}


def scaler_fix(Xtr: torch.Tensor, sd: torch.Tensor, fix: dict):
    """Step-0 scaler fix (04_CFM_completion). Returns (keep [1,D] float mask, info incl. 'sd').

    mode none       — current behaviour (keep all, σ = std + 1e-6).
    mode zero_dead  — dims constant on clean train get W = 0 (their exact L2 optimum;
                      L-BFGS from a random init leaves seed-dependent residue there).
    mode drop_rare  — dims with < min_active train images with x != 0 are excluded from
                      the fit and get W = 0 (covers zero_dead).
    mode floor      — σ_k ← max(σ_k, floor_frac · median_k σ_k), plus zero_dead.
    'active' = x != 0 (post-ReLU SAE acts are sparse; dense LAION z drops nothing)."""
    D = Xtr.shape[1]
    keep = torch.ones(1, D)
    info = {"sd": sd}
    if fix["mode"] == "none":
        return keep, {}
    n_act = (Xtr != 0).sum(0)
    const = Xtr.std(0) == 0
    if fix["mode"] in ("zero_dead", "floor"):
        drop = const
    elif fix["mode"] == "drop_rare":
        drop = const | (n_act < int(fix["min_active"]))
    else:
        raise ValueError(fix["mode"])
    keep[0, drop] = 0.0
    if fix["mode"] == "floor":
        f = float(fix["floor_frac"]) * float(sd.median())
        info["sigma_floor"] = f
        info["n_floored"] = int((sd < f).sum())
        info["sd"] = sd.clamp_min(f)
    info["n_dropped"] = int(drop.sum())
    return keep, info


def load_train_full(d: Path, classes, sub_ids, X_sub):
    """Merge the stream-read shards (extract_laion_imagenet_train.py) in train_ids.txt order and
    verify them against the cached 100/class subset features (same recipe -> cos >= 0.9999)."""
    ids = (HERE / "imagenet" / "laion_train_full" / "train_ids.txt").read_text().split()
    pos, X = {i: k for k, i in enumerate(ids)}, torch.empty(len(ids), 512)
    seen = 0
    for f in sorted(d.glob("shard*_of*.pt")):
        b = torch.load(f, map_location="cpu", weights_only=False)
        X[[pos[i] for i in b["image_ids"]]] = b["laion_z"].float()
        seen += len(b["image_ids"])
    assert seen == len(ids), f"shards cover {seen} of {len(ids)} train ids"
    sub = [k for k, i in enumerate(sub_ids) if i in pos]
    cos = torch.nn.functional.cosine_similarity(X[[pos[sub_ids[k]] for k in sub]], X_sub[sub].float(), dim=1)
    print(f"[train-full] n={len(ids)} verify vs cached subset: n={len(sub)} min cos={cos.min():.6f}", flush=True)
    assert cos.min() >= 0.9999, "full-train LAION z does not reproduce the cached subset features"
    cidx = {c: k for k, c in enumerate(classes)}
    y = torch.tensor([cidx[i.split("_")[0]] for i in ids], dtype=torch.long)
    return X, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--family", required=True, choices=tuple(CORE))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scaler-fix", default=None,
                    help="key of config.scaler_fixes; default = config.scaler_fix (none). A non-none "
                         "fix writes to <ds>/<family>__sfix-<name>/ (deployed heads untouched).")
    ap.add_argument("--train-full", default=None,
                    help="dir of laion_train_full shards + train_ids.txt: fit on the FULL train split "
                         "instead of the cached feature subset (ImageNet LAION-LP, 2026-10-07)")
    ap.add_argument("--l2-grid", type=float, nargs="+", default=None, help="override config head.l2_grid")
    ap.add_argument("--out-name", default=None, help="output subdir instead of <family> (deployed heads untouched)")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    if args.l2_grid:
        cfg["head"]["l2_grid"] = args.l2_grid
    ds, fam = args.dataset, args.family
    dev = args.device if torch.cuda.is_available() else "cpu"
    core = importlib.import_module("cbm.families").import_core(CORE[fam])
    lcfg = cfg["head"]
    fix_name = args.scaler_fix or cfg.get("scaler_fix", "none")
    fix = cfg.get("scaler_fixes", {}).get(fix_name, {"mode": "none"}) if fix_name != "none" else {"mode": "none"}
    out_dir = HERE / ds / (args.out_name or (fam if fix_name == "none" else f"{fam}__sfix-{fix_name}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sub_ids, Xtr, ytr, classes = core.load_emb_split(ds, "train")
    if args.train_full:
        Xtr, ytr = load_train_full(Path(args.train_full), classes, sub_ids, Xtr)
    _, Xva, yva, _ = core.load_emb_split(ds, "val")
    te_ids, Xte, yte, _ = core.load_emb_split(ds, "test")
    C = len(classes)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    keep, fix_info = scaler_fix(Xtr, sd, fix)
    if fix["mode"] != "none":
        sd = fix_info.pop("sd")
        print(f"[sfix] {fix_name} {fix} → {fix_info}", flush=True)
    std = lambda X: ((X.float() - mu) / sd) * keep
    print(f"[load] {ds}/{fam} D={Xtr.shape[1]} train={len(ytr)} val={len(yva)} test={len(yte)} "
          f"C={C} ({time.time()-t0:.0f}s)", flush=True)

    arts, sel = {}, None
    if fam == "laion_zs":
        t = torch.load(FEAT_ROOT / ds / "laion_text.pt", map_location="cpu", weights_only=False)
        assert list(t["classes"]) == classes, "laion_text class order != label order"
        tf = t["text_feats"].float()
        s_zs = cfg["zs_temperature"] / float(Xtr.norm(dim=1).mean())
        W, b = s_zs * tf * sd, s_zs * (mu @ tf.t()).squeeze(0)
        # Mathematically argmax-identical; float32 can flip exact near-ties between
        # classes (CUB: 1/5794 images). Tolerate ≤0.1 % and record the count; a
        # float64 recomputation must agree exactly, which proves they are ties.
        lin = (std(Xte) @ W.t() + b).argmax(1)
        cos = core.zs_logits(Xte, tf, cfg["zs_temperature"]).argmax(1)
        n_dis = int((lin != cos).sum())
        agree = 1 - n_dis / len(lin)
        z64, t64, mu64, sd64 = Xte.double(), tf.double(), mu.double(), sd.double()
        W64, b64 = s_zs * t64 * sd64, s_zs * (mu64 @ t64.t()).squeeze(0)
        dis64 = int((((z64 - mu64) / sd64 @ W64.t() + b64).argmax(1)
                     != (z64 / z64.norm(dim=1, keepdim=True) @ t64.t()).argmax(1)).sum())
        print(f"[zs] linear-vs-cosine disagree fp32={n_dis}/{len(lin)} fp64={dis64}", flush=True)
        assert agree >= 0.999 and dis64 == 0, (n_dis, dis64)
        md = out_dir / "zs_head"
        core.save_artifacts(md, mu, sd, W, b, {"kind": "laion_zero_shot", "templates": t["templates"],
                                               "argmax_agreement_vs_cosine": agree,
                                               "n_disagree_fp32": n_dis, "n_disagree_fp64": dis64,
                                               "git_sha": _git_sha()})
        arts["zs"] = core.load_artifacts(md, device=dev)
    elif fam == "cfm" and ds in cfg["released_probe"]:
        Wr = torch.load(cfg["released_probe"][ds], map_location="cpu", weights_only=False)
        Wr = (Wr["model"]["weight"] if "model" in Wr else Wr["weight"] if "weight" in Wr else Wr).float()
        Wr = Wr * keep  # scaler fix on a released probe = zero the dropped columns (no-op if none)
        W, b = Wr * sd, (Wr @ mu.t()).squeeze(1)
        diff = float(((std(Xte[:2000]) @ W.t() + b) - Xte[:2000].float() @ Wr.t()).abs().max())
        assert diff < 1e-2, f"folded scaler changed logits by {diff}"
        md = out_dir / "model_seed0"
        core.save_artifacts(md, mu, sd, W, b, {"kind": "released_cfm_probe_scaler_folded",
                                               "source": cfg["released_probe"][ds],
                                               "max_logit_diff": diff, "git_sha": _git_sha()})
        arts[0] = core.load_artifacts(md, device=dev)
    else:
        sel_path = out_dir / "l2_selection.json"
        if sel_path.exists():
            sel = json.loads(sel_path.read_text())
        else:
            npc = lcfg.get("sweep_n_per_class", {}).get(ds)
            sw = stratified_idx(ytr, npc, 0) if npc else torch.arange(len(ytr))
            sweep = {}
            for l2 in lcfg["l2_grid"]:
                W, b = core.fit_logistic(std(Xtr[sw]), ytr[sw], C, l2=l2, seed=0, device=dev,
                                         max_iter=lcfg["sweep_max_iter"])
                vm = metrics((std(Xva).to(dev) @ W.t() + b).cpu(), yva, C)
                sweep[str(l2)] = vm["auc"] if C == 2 else vm["acc"]
                print(f"[sweep] l2={l2:g} val={sweep[str(l2)]:.4f} ({time.time()-t0:.0f}s)", flush=True)
            best = max(sweep, key=sweep.get)
            sel = {"l2": float(best), "select_metric": "val_auc" if C == 2 else "val_acc",
                   "val": sweep, "sweep_n": len(sw)}
            if best in (str(lcfg["l2_grid"][0]), str(lcfg["l2_grid"][-1])):
                sel["warning"] = "selected λ at grid edge"
            sel_path.write_text(json.dumps(sel, indent=2))
        for s in cfg["seeds"]:
            md = out_dir / f"model_seed{s}"
            if not (md / "W_g.pt").exists():
                W, b = core.fit_logistic(std(Xtr), ytr, C, l2=sel["l2"], seed=s, device=dev,
                                         max_iter=lcfg["max_iter"])
                W = W * keep.to(W.device)  # dropped / train-constant dims: L2 optimum is 0
                vm = metrics((std(Xva).to(dev) @ W.t() + b).cpu(), yva, C)
                core.save_artifacts(md, mu, sd, W, b, {"l2": sel["l2"], "seed": s, "val": vm,
                                                       "scaler_fix": {"name": fix_name, **fix, **fix_info},
                                                       "n_train": len(ytr), "git_sha": _git_sha()})
                print(f"[fit] seed={s} val={vm} ({time.time()-t0:.0f}s)", flush=True)
            arts[s] = core.load_artifacts(md, device=dev)

    # --- eval: clean + 50 cells, head and head+ReStd -------------------------------
    row = {i: k for k, i in enumerate(te_ids)}

    def eval_x(x, y):
        x, y = x.float().to(dev), y.to(dev)
        x_rs = (x - x.mean(0, keepdim=True)) / (x.std(0, keepdim=True) + 1e-6)
        r = {}
        for s, a in arts.items():
            r[f"head_seed{s}"] = metrics(core.logits_from_std(core.std_acts_from_emb(x, a), a), y, C)
            r[f"restd_seed{s}"] = metrics(core.logits_from_std(x_rs, a), y, C)
        return r

    cells = {"clean": eval_x(Xte, yte)}
    corrs = resolve_corruptions(cfg["corruption_set"])
    for c in corrs:
        for s in cfg["severities"]:
            ids, x = core.load_cell(ds, "test", c, s)
            cells[f"{c}_s{s}"] = eval_x(x, yte[[row[i] for i in ids]])
    print(f"[eval] {len(cells)} cells ({time.time()-t0:.0f}s)", flush=True)

    models = list(cells["clean"].keys())
    mkeys = list(cells["clean"][models[0]].keys())
    agg = {}
    for m in models:
        agg[m] = {"clean": cells["clean"][m]}
        for s in cfg["severities"]:
            agg[m][f"sev{s}"] = {k: sum(cells[f"{c}_s{s}"][m][k] for c in corrs) / len(corrs) for k in mkeys}
        agg[m]["mean_corrupt"] = {k: sum(agg[m][f"sev{s}"][k] for s in cfg["severities"])
                                  / len(cfg["severities"]) for k in mkeys}
    first = next(iter(arts))
    summary = {"dataset": ds, "family": fam, "n_classes": C, "n_test": len(yte),
               "scaler_fix": {"name": fix_name, **fix, **fix_info},
               "feature_dim": int(Xtr.shape[1]), "l2_selection": sel, "git_sha": _git_sha(),
               "headline": {"head": agg[f"head_seed{first}"], "restd": agg[f"restd_seed{first}"]},
               "per_model": agg, "per_cell": cells}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    k = "auc" if C == 2 else "acc"
    for m in ("head", "restd"):
        h = summary["headline"][m]
        print(f"  {fam}/{m:5s} {k} clean={h['clean'][k]:.4f} " +
              " ".join(f"s{s}={h[f'sev{s}'][k]:.4f}" for s in cfg["severities"]) +
              f" meanC={h['mean_corrupt'][k]:.4f}")
    print(f"[done] {out_dir/'summary.json'} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

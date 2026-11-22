#!/usr/bin/env python
"""Per-concept class information, redundancy, head-weight and contribution concentration of the
deployed models on the CLEAN test set (curiosity measurement, added 2026-11-08). See config.yaml.

    python run.py                     # every row in config.runs, then aggregate
    python run.py --dataset cub       # every row of one dataset
    python run.py --dataset cub --family pcbm [--bank model_mmL]
    python run.py --aggregate-only

Per row: <dataset>/<family>[_<bank>].json. Restartable (skip unless --force). CPU only.
Head input ã = core.std_acts_from_emb(z) (clean-train standardization), contribution
φ_k = W[y,k] · ã_k on clean-correct test images, as experiments/concept_topk_stability.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from cbm.families import Family  # noqa: E402

NAMES = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "salfcbm": "SALF-CBM", "cfm": "CFM",
         "slcbm": "SL-CBM"}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(HERE.parents[1]), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def q(v: torch.Tensor) -> dict:
    v = v.double()
    return {"median": float(v.median()), "q25": float(torch.quantile(v, 0.25)),
            "q75": float(torch.quantile(v, 0.75)), "mean": float(v.mean())}


def std_acts(F: Family, x: torch.Tensor, bs: int = 4096) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([F.core.std_acts_from_emb(x[s:s + bs].float(), F.art).float().cpu()
                          for s in range(0, len(x), bs)])


def eta_squared(a: torch.Tensor, y: torch.Tensor, C: int):
    """Per-concept one-way ANOVA: eta^2 = SS_between / SS_total, and the bias-adjusted
    epsilon^2 = (SS_between - (C-1) MS_within) / SS_total. Accumulated in float64 by chunks."""
    N, K = a.shape
    n_c = torch.bincount(y, minlength=C).double()
    S = torch.zeros(C, K, dtype=torch.float64)
    tot, tot2 = torch.zeros(K, dtype=torch.float64), torch.zeros(K, dtype=torch.float64)
    for s in range(0, N, 4096):
        b = a[s:s + 4096].double()
        S.index_add_(0, y[s:s + 4096], b)
        tot += b.sum(0); tot2 += (b * b).sum(0)
    mu = tot / N
    ss_t = tot2 - N * mu * mu
    present = n_c > 0
    ss_b = ((S[present] ** 2) / n_c[present, None]).sum(0) - N * mu * mu
    ss_w = ss_t - ss_b
    Cp = int(present.sum())
    eta = ss_b / ss_t
    eps = (ss_b - (Cp - 1) * ss_w / (N - Cp)) / ss_t
    return eta, eps, ss_t / (N - 1)


def measure(ds: str, fam: str, bank: str | None, cfg: dict) -> dict:
    t0 = time.time()
    F = Family(ds, fam, device="cpu", bank=bank)
    W = F.art["W_g"].float().cpu()
    C, K = W.shape
    ids, x, y = F.clean("test")
    a = std_acts(F, x)
    del x
    N = len(y)
    with torch.no_grad():
        pred = F.core.logits_from_std(a, F.art).argmax(1).cpu()
    ok = pred == y
    print(f"[{ds}/{fam}{'/' + bank if bank else ''}] N={N} K={K} C={C} clean acc={ok.float().mean():.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    g = torch.Generator().manual_seed(int(cfg["seed"]))

    # 1. class information per concept
    eta, eps, var = eta_squared(a, y, C)
    live = var > 1e-10                                      # constant concepts: eta undefined
    e = eta[live]
    col = W.norm(dim=0)
    n_top = max(1, int(round(cfg["head_top_frac"] * K)))
    head_top = torch.argsort(col, descending=True)[:n_top]
    head_top = head_top[live[head_top]]
    info = {"eta2": q(e), "eps2": q(eps[live]),
            "share_eta2_below": float((e < cfg["eta_low"]).double().mean()),
            "top50_eta2_mean": float(e.sort(descending=True).values[:cfg["top_eta"]].mean()),
            "head_top10pct_eta2_mean": float(eta[head_top].mean()), "head_top10pct_n": n_top,
            "eta2_null_expectation": (C - 1) / (N - 1), "n_constant_concepts": int((~live).sum())}

    # 2. redundancy on an image subset (sample correlation matrix; scale-free)
    n_img = cfg["n_images_redundancy"].get(ds)
    sub = torch.randperm(N, generator=g)[:n_img] if n_img and n_img < N else torch.arange(N)
    L = torch.nonzero(live).squeeze(1)
    A = a[sub][:, L].double()
    A = (A - A.mean(0)) / A.std(0).clamp_min(1e-12)
    Kl = len(L)
    i = torch.randint(0, Kl, (cfg["n_pairs"] * 2,), generator=g)
    j = torch.randint(0, Kl, (cfg["n_pairs"] * 2,), generator=g)
    keep = (i != j).nonzero().squeeze(1)[:cfg["n_pairs"]]
    i, j = i[keep], j[keep]
    r = (A[:, i] * A[:, j]).sum(0) / (len(sub) - 1)
    Cm = A.t() @ A / (len(sub) - 1)                         # correlation matrix, trace = Kl
    pr = float(torch.diagonal(Cm).sum() ** 2 / (Cm * Cm).sum())  # (Σλ)^2 / Σλ^2 = tr^2 / ||C||_F^2
    del A, Cm
    red = {"mean_abs_corr": float(r.abs().mean()), "median_abs_corr": float(r.abs().median()),
           "participation_ratio": pr, "participation_ratio_over_K": pr / Kl,
           "n_images": len(sub), "n_concepts_used": Kl, "n_pairs": len(r)}

    # 3. head-weight concentration (per class row, averaged over classes)
    Wa = W.abs()
    Ws = Wa.sort(1, descending=True).values
    l1 = Wa.sum(1).clamp_min(1e-12)
    nnz = (W != 0).sum(1).double()
    head = {f"top{m}_l1_share": float((Ws[:, :m].sum(1) / l1).mean()) for m in cfg["head_topm"]}
    head.update({"nnz_per_class_mean": float(nnz.mean()), "nnz_per_class_median": float(nnz.median()),
                 "nnz_frac_of_K": float(nnz.mean() / K), "sparse": bool(float(nnz.mean()) < 0.5 * K)})

    # 4. contribution concentration on clean-correct images, true class
    k = cfg["contrib_topk"]
    sh, ipr, sh_signed = [], [], []
    idx = torch.nonzero(ok).squeeze(1)
    for s in range(0, len(idx), 4096):
        b = idx[s:s + 4096]
        phi = W[y[b]] * a[b]
        mag = phi.abs().double()
        tot = mag.sum(1).clamp_min(1e-12)
        sh.append(mag.topk(k, dim=1).values.sum(1) / tot)
        top_signed = torch.sort(phi, dim=1, descending=True, stable=True).indices[:, :k]
        sh_signed.append(mag.gather(1, top_signed).sum(1) / tot)
        p = mag / tot[:, None]
        ipr.append(1.0 / (p * p).sum(1))
    sh, ipr, sh_signed = torch.cat(sh), torch.cat(ipr), torch.cat(sh_signed)
    con = {"top5_abs_share_mean": float(sh.mean()), "top5_signed_share_mean": float(sh_signed.mean()),
           "eff_n_concepts_mean": float(ipr.mean()), "eff_n_concepts_median": float(ipr.median()),
           "eff_n_over_K": float(ipr.mean() / K), "n_pop": len(idx)}

    print(f"  eta2 med={info['eta2']['median']:.4f} top50={info['top50_eta2_mean']:.3f} "
          f"|r|={red['mean_abs_corr']:.3f} PR={pr:.1f} top5w={head['top5_l1_share']:.3f} "
          f"nnz={head['nnz_per_class_mean']:.1f} top5φ={con['top5_abs_share_mean']:.3f} "
          f"effN={con['eff_n_concepts_mean']:.1f} ({time.time()-t0:.0f}s)", flush=True)
    return {"dataset": ds, "family": fam, "bank": bank, "model_dir": str(F.model_dir), "K": K, "C": C,
            "n_test": N, "clean_acc": float(ok.float().mean()), "class_info": info, "redundancy": red,
            "head": head, "contribution": con, "git_sha": git_sha(), "seconds": time.time() - t0}


def row_path(ds, fam, bank):
    return HERE / ds / (f"{fam}_{bank.removeprefix('model_')}.json" if bank else f"{fam}.json")


def label(fam, bank, ds):
    if not bank:
        return NAMES[fam]
    return f"{NAMES[fam]} ({bank.removeprefix('model_')}, secondary)"


def aggregate(cfg: dict) -> None:
    rows = []
    for ds, runs in cfg["runs"].items():
        for spec in runs:
            fam, _, bank = spec.partition(":")
            p = row_path(ds, fam, bank or None)
            if p.exists():
                d = json.loads(p.read_text())
                d["label"] = label(fam, bank or None, ds)
                rows.append(d)
    (HERE / "summary.json").write_text(json.dumps({"config": cfg, "rows": rows, "git_sha": git_sha()}, indent=1))
    f3 = lambda v: f"{v:.3f}"
    tabs = [
        ("1. Class information per concept (eta^2 of ã_k vs. class; null E[eta^2] = (C-1)/(N-1))",
         ["K", "eta² median [q25, q75]", "eps² median", "share eta²<0.01", "top-50 mean", "head top-10 % mean", "null E"],
         lambda d: [d["K"], f"{d['class_info']['eta2']['median']:.3f} [{d['class_info']['eta2']['q25']:.3f}, "
                    f"{d['class_info']['eta2']['q75']:.3f}]", f3(d["class_info"]["eps2"]["median"]),
                    f3(d["class_info"]["share_eta2_below"]), f3(d["class_info"]["top50_eta2_mean"]),
                    f3(d["class_info"]["head_top10pct_eta2_mean"]), f3(d["class_info"]["eta2_null_expectation"])]),
        ("2. Redundancy (sample correlation of ã; PR = participation ratio of its eigenvalues)",
         ["K", "mean |r| (2000 pairs)", "median |r|", "PR", "PR / K", "images"],
         lambda d: [d["K"], f3(d["redundancy"]["mean_abs_corr"]), f3(d["redundancy"]["median_abs_corr"]),
                    f"{d['redundancy']['participation_ratio']:.1f}", f3(d["redundancy"]["participation_ratio_over_K"]),
                    d["redundancy"]["n_images"]]),
        ("3. Head-weight concentration (per class row, mean over classes)",
         ["K", "top-5 share of L1", "top-20 share of L1", "nnz / class (mean)", "nnz / K"],
         lambda d: [d["K"], f3(d["head"]["top5_l1_share"]), f3(d["head"]["top20_l1_share"]),
                    f"{d['head']['nnz_per_class_mean']:.1f}", f3(d["head"]["nnz_frac_of_K"])]),
        ("4. Contribution concentration (clean-correct test images, true class, φ_k = W[y,k]·ã_k)",
         ["K", "top-5 share of Σ|φ| (by |φ|)", "top-5 share (signed top-5, Ch 4)", "eff. n (1/Σp²) mean",
          "eff. n median", "eff. n / K", "n images"],
         lambda d: [d["K"], f3(d["contribution"]["top5_abs_share_mean"]), f3(d["contribution"]["top5_signed_share_mean"]),
                    f"{d['contribution']['eff_n_concepts_mean']:.1f}", f"{d['contribution']['eff_n_concepts_median']:.1f}",
                    f3(d["contribution"]["eff_n_over_K"]), d["contribution"]["n_pop"]]),
    ]
    md = ["# Concept information per model (clean test, deployed models)", "",
          "Generated by run.py from <dataset>/<model>.json. Definitions in config.yaml.", ""]
    for title, cols, fn in tabs:
        md += [f"## {title}", "", "| dataset | model | " + " | ".join(cols) + " |",
               "|---|---|" + "---|" * len(cols)]
        for d in rows:
            md.append(f"| {d['dataset']} | {d['label']} | " + " | ".join(str(c) for c in fn(d)) + " |")
        md.append("")
    (HERE / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset")
    ap.add_argument("--family")
    ap.add_argument("--bank", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    torch.manual_seed(int(cfg["seed"]))
    if not args.aggregate_only:
        if args.family:
            todo = [(args.dataset, args.family, args.bank)]
        else:                                   # every row (of --dataset, if given)
            todo = [(ds, s.partition(":")[0], s.partition(":")[2] or None)
                    for ds, runs in cfg["runs"].items() for s in runs if args.dataset in (None, ds)]
        for ds, fam, bank in todo:
            out = row_path(ds, fam, bank)
            if out.exists() and not args.force:
                print(f"[skip] {out} exists"); continue
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(measure(ds, fam, bank, cfg), indent=1))
    aggregate(cfg)


if __name__ == "__main__":
    main()

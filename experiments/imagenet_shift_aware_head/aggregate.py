#!/usr/bin/env python
"""Aggregate the shift-aware ridge head (version 1, 2026-10-30) -> summary.{md,json}.

    python aggregate.py            # results/
    python aggregate.py --smoke    # results_smoke/

Selections per arm: lambda by clean hold acc (source-free) and by sev-3 corrupted-train pool acc
(source-available). Matched clean: for each d_k lambda, the uniform lambda with the closest clean hold
acc. CIs: paired bootstrap over test images (1,000 draws) on seed-mean per-image correctness.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from datasets.paths import DATA_DIR  # noqa: E402

CFG = yaml.safe_load((HERE / "config.yaml").read_text())
NAME = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM-mmL"}
METRICS = ["acc_clean_hold", "acc_corrupt_pool", "clean", "sev3_mean", "all_sev_mean"]
EROS = ["m_mean", "m_rel_median", "erased_frac", "unstable_decile_share_signed", "unstable_decile_share_abs"]


def pct(x):
    return "–" if x is None else f"{100 * x:.2f}"


def load_arm(res, img, fam, arm):
    d = res / fam / arm
    if not d.exists():
        return {}
    out = {}
    for f in sorted(d.glob("lam*_seed*.json")):
        i, s = map(int, re.match(r"lam(\d+)_seed(\d+)", f.stem).groups())
        r = json.loads(f.read_text())
        out.setdefault(i, {"lambda": r["lambda"], "runs": {}})["runs"][s] = r
    for i, g in out.items():
        runs = list(g["runs"].values())
        for m in METRICS:
            v = [r[m] for r in runs]
            g[m], g[m + "_sd"] = float(np.mean(v)), float(np.std(v))
        for m in EROS:
            g[m] = float(np.mean([r["erosion"][m] for r in runs]))
        g["n_seeds"] = len(runs)
        g["n_iter"] = [r["fit"]["n_iter"] for r in runs]
        g["grad_max_abs"] = max(r["fit"]["grad_max_abs"] for r in runs)
        ims = [torch.load(img / fam / arm / f"lam{i}_seed{s}.pt") for s in g["runs"]]
        g["img"] = {k: torch.stack([m[k] for m in ims]).mean(0) for k in ("clean", "sev3", "all")}
        del g["runs"]
    return out


def boot(d, B):
    m = d[B].mean(1)
    return [float(m.quantile(0.025)), float(m.quantile(0.975))]


def select(grid, key):
    return max(grid, key=lambda i: (round(grid[i][key], 6), -i)) if grid else None   # ties -> smaller lambda


def refs(fam):
    out = {}
    x = json.loads((ROOT / f"experiments/post_hoc_adaptation_xfamily/recovery/imagenet/{fam}.json").read_text())
    for k, lab in (("restd", "ReStd (source-free)"), ("lpr", "LPR (source-available)")):
        sv = x["methods"][k]
        out[lab] = {"clean": x["clean"][k], "sev3_mean": sv["sev3"], "all_sev_mean": float(np.mean(list(sv.values())))}
    if fam == "dcbm":
        t = json.loads((ROOT / "experiments/imagenet_pruned_bank_deployed_retrain/summary.json").read_text())["table"]
    else:
        t = [r for r in json.loads((ROOT / "experiments/imagenet_pruned_concepts_family_retrain/summary.json").read_text())["table"]
             if r["family"] in (fam, f"{fam}_mmL")]
    dk = [r for r in t if re.fullmatch(r"dk\d+", r["arm"])]
    if dk:
        r = max(dk, key=lambda r: r["corrupt_m"])
        out[f"retrain-pruned d_k K={r['K']} (best K, test-picked)"] = {"clean": r["clean_m"], "sev3_mean": r["corrupt_m"], "all_sev_mean": None}
    c = json.loads((ROOT / "experiments/imagenet_pruned_valpool_refit/comparison.json").read_text())[NAME[fam]]
    vp = c["rows"].get("val-pool refit", {})
    for k, lab in (("full bank", "val-pool refit full bank (family recipe)"), ("d_k@K_best", f"val-pool refit d_k K={c['K_best']}")):
        if k in vp and vp[k]:
            out[lab] = {"clean": vp[k]["clean"] / 100, "sev3_mean": vp[k]["corrupt"] / 100, "all_sev_mean": None}
    return out


def family_block(res, img, fam, B):
    dep_f = res / fam / "deployed" / "deployed.json"
    if not dep_f.exists():
        return None
    dep = json.loads(dep_f.read_text())
    dep_img = torch.load(img / fam / "deployed" / "deployed.pt")
    arms = {a: load_arm(res, img, fam, a) for a in CFG["arms"]}
    rows, J = [], {"family": fam, "K": dep["K"], "deployed": {m: dep.get(m) for m in METRICS}, "grid": {}, "rows": []}
    J["deployed"]["erosion"] = dep["erosion"]

    def row(label, g, vs_uniform=None, extra=""):
        r = {"label": label, "lambda": g.get("lambda"), "clean": g["clean"], "sev3_mean": g["sev3_mean"],
             "all_sev_mean": g["all_sev_mean"], "hold": g.get("acc_clean_hold"), "pool": g.get("acc_corrupt_pool"),
             "sev3_sd": g.get("sev3_mean_sd"), "n_seeds": g.get("n_seeds"), "note": extra}
        if "img" in g:
            d = g["img"]["sev3"] - dep_img["sev3"]
            r["d_sev3_vs_dep"], r["d_sev3_vs_dep_ci"] = float(d.mean()), boot(d, B)
            r["d_clean_vs_dep"] = float((g["img"]["clean"] - dep_img["clean"]).mean())
            if vs_uniform is not None:
                d = g["img"]["sev3"] - vs_uniform["img"]["sev3"]
                r["d_sev3_vs_matched_u"], r["d_sev3_vs_matched_u_ci"] = float(d.mean()), boot(d, B)
                r["matched_u_lambda"], r["matched_u_hold"] = vs_uniform["lambda"], vs_uniform["acc_clean_hold"]
        for m in EROS:
            r[m] = g.get(m, g.get("erosion", {}).get(m))
        J["rows"].append(r)
        return r

    row("deployed", {**dep, "erosion": dep["erosion"]})
    U, D = arms["uniform"], arms["dk"]

    def matched(gd):
        return min(U.values(), key=lambda g: abs(g["acc_clean_hold"] - gd["acc_clean_hold"])) if U else None

    for key, sel in (("acc_clean_hold", "clean-hold λ"), ("acc_corrupt_pool", "sev-3 pool λ")):
        iu = select(U, key)
        if iu is not None:
            row(f"uniform ridge, {sel}", U[iu])
        idk = select(D, key)
        if idk is not None:
            row(f"d_k ridge, {sel}", D[idk], vs_uniform=matched(D[idk]))
        D4 = arms.get("dk4", {})
        i4 = select(D4, key)
        if i4 is not None:
            row(f"[sensitivity] d_k^4 ridge, {sel}", D4[i4], vs_uniform=matched(D4[i4]))
        # permuted control: per-perm selection, then mean over perms
        P = [arms[p] for p in ("perm0", "perm1", "perm2") if arms[p]]
        if P:
            sels = [p[select(p, key)] for p in P]
            g = {m: float(np.mean([s[m] for s in sels])) for m in METRICS}
            g.update({m: float(np.mean([s[m] for s in sels])) for m in EROS})
            g["img"] = {k: torch.stack([s["img"][k] for s in sels]).mean(0) for k in ("clean", "sev3", "all")}
            g["lambda"] = [s["lambda"] for s in sels]
            g["sev3_mean_sd"] = float(np.std([s["sev3_mean"] for s in sels]))
            g["n_seeds"] = len(sels)
            row(f"permuted-d_k ridge, {sel} (mean of {len(sels)} perms)", g, vs_uniform=None,
                extra="sd = across perms")
    # matched-clean pairs over the whole d_k grid
    J["matched_pairs"] = []
    for i, gd in sorted(D.items()):
        gu = matched(gd)
        if gu is None:
            break
        d = gd["img"]["sev3"] - gu["img"]["sev3"]
        J["matched_pairs"].append({"dk_lambda": gd["lambda"], "u_lambda": gu["lambda"], "dk_hold": gd["acc_clean_hold"],
                                   "u_hold": gu["acc_clean_hold"], "dk_clean": gd["clean"], "u_clean": gu["clean"],
                                   "dk_sev3": gd["sev3_mean"], "u_sev3": gu["sev3_mean"], "d_sev3": float(d.mean()),
                                   "d_sev3_ci": boot(d, B), "dk_erased": gd["erased_frac"], "u_erased": gu["erased_frac"]})
    for a, grid in arms.items():
        J["grid"][a] = {f"{g['lambda']:.3g}": {k: v for k, v in g.items() if k != "img"} for i, g in sorted(grid.items())}
    J["refs"] = refs(fam)
    return J


def render(J):
    fam, L = J["family"], []
    L.append(f"## {NAME[fam]} (K = {J['K']})\n")
    L.append("Top-1 %, full 50k test. sev-3 = mean of the ten sev-3 cells; all-sev = mean of 50 cells. Δ in pp, 95 % paired bootstrap CI. "
             "Erosion on sev-3 cells, clean-correct images, competitor = clean runner-up: m̄ = mean logit-margin change, "
             "erased = % with m < −margin_clean, top-dec = share of mean m (signed) / of Σ|contribution| (abs) from the 10 % highest-d_k concepts.\n")
    L.append("| head | λ | clean | sev-3 | all-sev | Δ sev-3 vs deployed [CI] | Δ sev-3 vs matched uniform [CI] | m̄ | erased % | top-dec signed / abs |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in J["rows"]:
        lam = r["lambda"]
        lam = "–" if lam is None else (f"{lam:.2g}" if not isinstance(lam, list) else "/".join(f"{x:.2g}" for x in lam))
        dd = "–" if "d_sev3_vs_dep" not in r else f"{100 * r['d_sev3_vs_dep']:+.2f} [{100 * r['d_sev3_vs_dep_ci'][0]:+.2f}, {100 * r['d_sev3_vs_dep_ci'][1]:+.2f}]"
        du = "–" if "d_sev3_vs_matched_u" not in r else (f"{100 * r['d_sev3_vs_matched_u']:+.2f} [{100 * r['d_sev3_vs_matched_u_ci'][0]:+.2f}, "
                                                        f"{100 * r['d_sev3_vs_matched_u_ci'][1]:+.2f}] (u λ={r['matched_u_lambda']:.2g})")
        sd = f" ±{100 * r['sev3_sd']:.2f}" if r.get("sev3_sd") else ""
        L.append(f"| {r['label']} | {lam} | {pct(r['clean'])} | {pct(r['sev3_mean'])}{sd} | {pct(r['all_sev_mean'])} | {dd} | {du} | "
                 f"{r['m_mean']:.3f} | {100 * r['erased_frac']:.2f} | {r['unstable_decile_share_signed']:.3f} / {r['unstable_decile_share_abs']:.3f} |")
    for lab, v in J["refs"].items():
        L.append(f"| ref: {lab} | – | {pct(v['clean'])} | {pct(v['sev3_mean'])} | {pct(v['all_sev_mean'])} | "
                 f"{100 * (v['sev3_mean'] - J['deployed']['sev3_mean']):+.2f} | – | – | – | – |")
    L.append("\nMatched clean accuracy (each d_k λ vs the uniform λ with the closest clean-hold accuracy):\n")
    L.append("| d_k λ | u λ | hold d_k / u | clean d_k / u | sev-3 d_k / u | Δ sev-3 [CI] | erased % d_k / u |")
    L.append("|---|---|---|---|---|---|---|")
    for p in J["matched_pairs"]:
        L.append(f"| {p['dk_lambda']:.2g} | {p['u_lambda']:.2g} | {pct(p['dk_hold'])} / {pct(p['u_hold'])} | {pct(p['dk_clean'])} / {pct(p['u_clean'])} | "
                 f"{pct(p['dk_sev3'])} / {pct(p['u_sev3'])} | {100 * p['d_sev3']:+.2f} [{100 * p['d_sev3_ci'][0]:+.2f}, {100 * p['d_sev3_ci'][1]:+.2f}] | "
                 f"{100 * p['dk_erased']:.2f} / {100 * p['u_erased']:.2f} |")
    L.append("\nFull λ grid (seed mean; sev-3 sd over seeds; iters per seed):\n")
    L.append("| arm | λ | hold | pool sev-3 | clean | sev-3 | all-sev | erased % | top-dec abs | iters |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for a, grid in J["grid"].items():
        for lam, g in grid.items():
            L.append(f"| {a} | {lam} | {pct(g['acc_clean_hold'])} | {pct(g['acc_corrupt_pool'])} | {pct(g['clean'])} | "
                     f"{pct(g['sev3_mean'])} ±{100 * g['sev3_mean_sd']:.2f} | {pct(g['all_sev_mean'])} | {100 * g['erased_frac']:.2f} | "
                     f"{g['unstable_decile_share_abs']:.3f} | {g['n_iter']} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    res = HERE / ("results_smoke" if a.smoke else "results")
    img = DATA_DIR / "shift_aware_head" / ("img_smoke" if a.smoke else "img")
    out, md = {}, ["# Shift-aware ridge head (ImageNet, CLIP ViT-B/16)\n"]
    for fam in CFG["families"]:
        n = None
        f = res / fam / "deployed" / "deployed.json"
        if f.exists():
            n = json.loads(f.read_text())["n_test"]
        if n is None:
            continue
        g = torch.Generator().manual_seed(CFG["bootstrap"]["seed"])
        B = torch.randint(0, n, (CFG["bootstrap"]["n_draws"], n), generator=g)
        J = family_block(res, img, fam, B)
        if J:
            out[fam] = J
            md.append(render(J))
    sfx = "_smoke" if a.smoke else ""
    (HERE / f"summary{sfx}.json").write_text(json.dumps(out, indent=1))
    sm = HERE / f"summary{sfx}.md"
    if sm.exists() and "\n## Reading" in sm.read_text():   # keep the hand-written Reading across re-runs (2026-10-30)
        rd = "## Reading" + sm.read_text().split("\n## Reading", 1)[1].split("\n## DCBM", 1)[0]
        md.insert(1, rd.rstrip() + "\n")
    sm.write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""E16 aggregate -> k_sweep_tuned.{md,json} + figures/<family>_k_sweep_tuned.pdf.

Version 1, 2026-11-01. Reads E7 cells (dcbm*/, family*/, reg_sweep_trainpool.jsonl; read only)
and E16 cells (k_sweep/, fulldata_dcbm_lam0.1/, k_sweep_trainpool.jsonl). Per family:
 (i)  strength x arm table at K_submitted (E7 grid extended with x0.03 / x0.01 for DCBM, PCBM-mmL);
 (ii) K curve at the tuned strength. Candidate strengths = the two best at K_submitted by
      selection metric (a) of the d_k arm (sev-3 accuracy on the corrupted TRAIN pool; ties to the
      E16 config). Per K the strength is the argmax of (a) for d_k<K> over the two candidates; the
      random arm and the full bank are read at the same strength. Rule (b) (clean 10 % hold) is
      reported alongside. Test is never used for selection.
 (iii) DCBM full-data control: parent recipe on the 1.15M train split at lambda_1 x0.1 vs x1.
All accuracies top-1 %, 3-seed means (random = mean of three draws); std in the JSON.

Version 3, 2026-11-19: block (vi) = every K at the the head-protocol table tuned strength (fixed, no per-K choice), for the
protocol_kdagger_table K grid; blocks (i)-(v) unchanged.

Version 2, 2026-11-06: `--replot FAMILY OUT` redraws one K-sweep figure from k_sweep_tuned.json with the legend
"full set" (paper term "concept set") and writes it to OUT; nothing is re-aggregated and figures/ is not touched.

    python experiments/imagenet_pruned_valpool_refit/aggregate_k_sweep.py --replot DCBM figures/app_e_ksweep_dcbm.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PARENT = REPO / "experiments/imagenet_pruned_bank_deployed_retrain"
FIG = HERE / "figures"
SEEDS = (0, 1, 2)
FAM = {  # name: key, K_sub, K_full, deployed (clean, corr), strength grid, K sweep, slug
    "DCBM": dict(key="dcbm", ksub=400, kfull=2048, dep=(69.77, 45.13), base=1e-4,
                 grid=["0.01", "0.03", "0.1", "0.3", "1", "3", "10"], ks=[100, 400, 800, 1200], slug="dcbm"),
    "LF-CBM": dict(key="lfcbm", ksub=800, kfull=4589, dep=(75.48, 53.20), base=1e-4,
                   grid=["0.1", "0.3", "1", "3", "10"], ks=[400, 800, 1600, 3600], slug="lfcbm"),
    "PCBM-mmL": dict(key="pcbm_mmL", ksub=800, kfull=4589, dep=(72.04, 49.68), base=2e-4,
                     grid=["0.01", "0.03", "0.1", "0.3", "1", "3", "10"], ks=[400, 800, 1600, 4000], slug="pcbm_mmL"),
}
E7_MULTS = {"0.1", "0.3", "1", "3", "10"}


def e7sfx(m):
    return "" if m == "1" else f"_lam{m}"


def _jsonl(f):
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def dcbm_test(m):
    """{(arm, seed): (clean, corr)} fractions, union of E7 and E16 roots (last row wins)."""
    out = {}
    roots = ([HERE / f"dcbm{e7sfx(m)}"] if m in E7_MULTS else []) + [HERE / "k_sweep" / f"dcbm_lam{m}"]
    for r in roots:
        for row in _jsonl(r / "eval_results.jsonl"):
            out[(row["arm"], row["seed"])] = (row["clean"], row["corrupt_mean"])
    return out


def family_test(key, m, arm, s):
    for r in ([HERE / f"family{e7sfx(m)}"] if m in E7_MULTS else []) + [HERE / "k_sweep" / f"family_lam{m}"]:
        f = r / "runs" / key / f"{arm}_seed{s}.json"
        if f.exists():
            d = json.loads(f.read_text())
            return d["clean"], d["corrupt_sev3"]
    return None


SEL = {}
for row in _jsonl(HERE / "reg_sweep_trainpool.jsonl") + _jsonl(HERE / "k_sweep_trainpool.jsonl"):
    SEL[(row["model"], row["mult"], row["arm"], row["seed"])] = row
_DT = {}


def cell(key, m, arm):
    """3-seed stats for (family, mult, arm) on test + selection metrics."""
    if key == "dcbm":
        if m not in _DT:
            _DT[m] = dcbm_test(m)
        vals = [_DT[m][(arm, s)] for s in SEEDS if (arm, s) in _DT[m]]
    else:
        vals = [v for s in SEEDS if (v := family_test(key, m, arm, s)) is not None]
    sa = [SEL[(key, m, arm, s)] for s in SEEDS if (key, m, arm, s) in SEL]
    st = lambda v: (100 * float(np.mean(v)), 100 * float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
    c = st([v[0] for v in vals]) if vals else (None, None)
    x = st([v[1] for v in vals]) if vals else (None, None)
    return {"clean": c[0], "clean_std": c[1], "corrupt": x[0], "corrupt_std": x[1], "n": len(vals),
            "sel_a": 100 * float(np.mean([r["trainpool_sev3"] for r in sa])) if len(sa) == 3 else None,
            "sel_b": 100 * float(np.mean([r["hold_clean"] for r in sa])) if len(sa) == 3 else None}


def f2(x, sign=False):
    return "–" if x is None else (f"{x:+.2f}" if sign else f"{x:.2f}")


def sub(a, b):
    return None if a is None or b is None else a - b


def cc(c, n=True):
    s = f"{f2(c['clean'])} / {f2(c['corrupt'])}"
    return s + (f" (n={c['n']})" if n and c["n"] not in (0, 3) else "")


def parent_dcbm(arm):
    rows = {}
    for r in _jsonl(PARENT / "eval_results.jsonl"):
        if r["arm"] == arm:
            rows[r["seed"]] = (r["clean"], r["corrupt_mean"])
    return rows


def stats(rows):
    v = [rows[s] for s in SEEDS if s in rows]
    if not v:
        return {"clean": None, "corrupt": None, "clean_std": None, "corrupt_std": None, "n": 0}
    a = np.asarray(v) * 100
    sd = a.std(0, ddof=1) if len(a) > 1 else np.zeros(2)
    return {"clean": float(a[:, 0].mean()), "corrupt": float(a[:, 1].mean()),
            "clean_std": float(sd[0]), "corrupt_std": float(sd[1]), "n": len(v)}


TUNED_MULT = {"DCBM": "0.1", "LF-CBM": "0.3", "PCBM-mmL": "0.1"}   # the head-protocol table tuned strength (rule (a) at K*)


def k_grid_fixed():
    """Block (vi), version 3 (2026-11-19): every K run at the the head-protocol table tuned strength, read at that one
    strength (no per-K choice between candidates as in (ii)); E7 + E16 + protocol_kdagger_table cells."""
    md = ["## (vi) Retrain K grid at the the head-protocol table tuned strength (fixed over K; added 2026-11-19)", "",
          "Strength = the rule-(a) choice at K* (DCBM x0.1, LF-CBM x0.3, PCBM-mmL x0.1), the same for every K and arm. "
          "Top-1 % clean / corrupted, 3-seed means (n shown if not 3); derived in pp.", ""]
    res = {}
    for name, F in FAM.items():
        key, kfull, (dc, dx), m = F["key"], F["kfull"], F["dep"], TUNED_MULT[name]
        if key == "dcbm":
            arms = {a for (a, s) in dcbm_test(m)}
        else:
            roots = ([HERE / f"family{e7sfx(m)}"] if m in E7_MULTS else []) + [HERE / "k_sweep" / f"family_lam{m}"]
            arms = {f.stem.rsplit("_seed", 1)[0] for r in roots for f in (r / "runs" / key).glob("*_seed*.json")}
        ks = sorted(int(a[2:]) for a in arms if a.startswith("dk") and a[2:].isdigit())
        fu = cell(key, m, "full")
        md += [f"### {name} (x{m}; deployed {dc:.2f} / {dx:.2f}; full bank {cc(fu)})", "",
               "| K (K/K_full) | d_k | random | d_k − deployed | d_k − full | d_k − random |", "|---|---|---|---|---|---|"]
        rows = []
        for K in ks:
            d, r = cell(key, m, f"dk{K}"), cell(key, m, f"rand{K}")
            q = lambda a, b: f"{f2(sub(a['clean'], b[0]), 1)} / {f2(sub(a['corrupt'], b[1]), 1)}"  # noqa: E731
            md.append(f"| {K} ({K / kfull:.2f}) | {cc(d)} | {cc(r)} | {q(d, (dc, dx))} | "
                      f"{q(d, (fu['clean'], fu['corrupt']))} | {q(d, (r['clean'], r['corrupt']))} |")
            rows.append({"K": K, "K_frac": K / kfull, "mult": m, "dk": d, "rand": r, "full": fu})
        res[name] = rows
        md.append("")
    return md, res


def main() -> None:
    res, md = {}, ["# E16: tuned-strength K sweep of the val-pool refit (ImageNet, CLIP ViT-B/16)", "",
                   "Head refit on 90 % of the 128k val pool with each family's own regularizer at strength = "
                   "mult x deployed. Top-1 %, clean (full 50k test) / corrupted (sev-3 mean over ten corruptions, "
                   "full 50k); 3-seed means (random = mean of three draws). Selection (a) = sev-3 accuracy on the "
                   "corrupted ImageNet TRAIN pool (disjoint from the fit pool and from test); (b) = clean accuracy on "
                   "the 10 % val-pool hold slice. Test is never used for selection. E7 cells reused, not rerun.", ""]
    for name, F in FAM.items():
        key, ksub, kfull, (dc, dx) = F["key"], F["ksub"], F["kfull"], F["dep"]
        dk, rd = f"dk{ksub}", f"rand{ksub}"
        R = {"K_sub": ksub, "K_full": kfull, "deployed": {"clean": dc, "corrupt": dx}, "grid": {}, "k_curve": []}
        # ---- (i) strength x arm at K_sub
        for m in F["grid"]:
            R["grid"][m] = {a: cell(key, m, a) for a in ("full", dk, rd)}
        md += [f"## {name} (K_sub = {ksub}, K_full = {kfull}; deployed head {dc:.2f} / {dx:.2f})", "",
               f"### (i) Strength x arm at K = {ksub}", "",
               f"| strength (x deployed) | full | d_k{ksub} | rand{ksub} | d_k − deployed | d_k − random corr | d_k − full corr | sel (a) full / d_k / rand | sel (b) full / d_k / rand |",
               "|---|---|---|---|---|---|---|---|---|"]
        for m in F["grid"]:
            g = R["grid"][m]
            md.append(f"| {F['base'] * float(m):.0e} (x{m}) | {cc(g['full'])} | {cc(g[dk])} | {cc(g[rd])} | "
                      f"{f2(sub(g[dk]['clean'], dc), 1)} / **{f2(sub(g[dk]['corrupt'], dx), 1)}** | "
                      f"{f2(sub(g[dk]['corrupt'], g[rd]['corrupt']), 1)} | {f2(sub(g[dk]['corrupt'], g['full']['corrupt']), 1)} | "
                      f"{f2(g['full']['sel_a'])} / {f2(g[dk]['sel_a'])} / {f2(g[rd]['sel_a'])} | "
                      f"{f2(g['full']['sel_b'])} / {f2(g[dk]['sel_b'])} / {f2(g[rd]['sel_b'])} |")
        chosen = {}
        for a in ("full", dk, rd):
            for rule in ("a", "b"):
                cand = {m: R["grid"][m][a][f"sel_{rule}"] for m in F["grid"] if R["grid"][m][a][f"sel_{rule}"] is not None}
                chosen.setdefault(a, {})[rule] = max(cand, key=cand.get) if cand else None
        R["chosen_at_Ksub"] = chosen
        md += ["", "Chosen strength at K_sub, rule (a) / (b): " + "; ".join(
            f"{a} x{chosen[a]['a']} / x{chosen[a]['b']}" for a in chosen), ""]
        # ---- (ii) K curve
        cand_a = {m: R["grid"][m][dk]["sel_a"] for m in F["grid"] if R["grid"][m][dk]["sel_a"] is not None}
        cands = sorted(cand_a, key=cand_a.get, reverse=True)[:2]
        R["candidates"] = cands
        md += [f"### (ii) K curve at the tuned strength (candidates x{' and x'.join(cands)}: the two best d_k{ksub} "
               f"strengths by (a))", "",
               "| K (K/K_full) | x (a) [x (b)] | d_k | random | full bank @x | deployed | d_k − deployed | "
               "pruning: d_k − full | reg + pool: full − deployed | d_k − random | beats deployed, ≤ 0.5 pp clean cost |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for K in F["ks"]:
            per = {m: {"dk": cell(key, m, f"dk{K}"), "rand": cell(key, m, f"rand{K}"), "full": cell(key, m, "full")}
                   for m in cands}
            ok = {m: p["dk"]["sel_a"] for m, p in per.items() if p["dk"]["sel_a"] is not None}
            okb = {m: p["dk"]["sel_b"] for m, p in per.items() if p["dk"]["sel_b"] is not None}
            if not ok:
                R["k_curve"].append({"K": K, "complete": False, "per_strength": per})
                md.append(f"| {K} ({K / kfull:.2f}) | pending | | | | | | | | | |")
                continue
            m = max(ok, key=ok.get)
            mb = max(okb, key=okb.get) if okb else None
            p = per[m]
            d, r, fu = p["dk"], p["rand"], p["full"]
            row = {"K": K, "K_frac": K / kfull, "mult_a": m, "mult_b": mb, "complete": len(ok) == len(cands),
                   "dk": d, "rand": r, "full": fu,
                   "dk_minus_deployed": [sub(d["clean"], dc), sub(d["corrupt"], dx)],
                   "pruning_dk_minus_full": [sub(d["clean"], fu["clean"]), sub(d["corrupt"], fu["corrupt"])],
                   "regpool_full_minus_deployed": [sub(fu["clean"], dc), sub(fu["corrupt"], dx)],
                   "dk_minus_random": [sub(d["clean"], r["clean"]), sub(d["corrupt"], r["corrupt"])],
                   "per_strength": per}
            row["beats_deployed"] = (d["corrupt"] is not None and d["corrupt"] > dx and d["clean"] >= dc - 0.5)
            if mb and mb != m:
                row["dk_at_b"] = per[mb]["dk"]
            R["k_curve"].append(row)
            q = lambda v: f"{f2(v[0], 1)} / {f2(v[1], 1)}"
            md.append(f"| {K} ({K / kfull:.2f}) | x{m} [x{mb}]{'' if row['complete'] else ' (partial)'} | {cc(d)} | {cc(r)} | {cc(fu)} | "
                      f"{dc:.2f} / {dx:.2f} | {q(row['dk_minus_deployed'])} | {q(row['pruning_dk_minus_full'])} | "
                      f"{q(row['regpool_full_minus_deployed'])} | {q(row['dk_minus_random'])} | {'yes' if row['beats_deployed'] else 'no'} |")
        plateau = [r["K"] for r in R["k_curve"] if r.get("beats_deployed")]
        R["plateau_K"] = plateau
        md += ["", f"Derived columns are clean / corrupted (pp). d_k beats the deployed head at ≤ 0.5 pp clean cost for "
               f"K ∈ {{{', '.join(map(str, plateau)) or 'none'}}}.", ""]
        res[name] = R
        plot(name, F, R)
    # ---- (iii) DCBM full-data control
    fd = HERE / "fulldata_dcbm_lam0.1"
    ctl = {}
    for arm in ("full", "dk1200"):
        fdr = {}
        for r in _jsonl(fd / "eval_results.jsonl"):
            if r["arm"] == arm:
                fdr[r["seed"]] = (r["clean"], r["corrupt_mean"])
        ctl[arm] = {"train1.15M_x1 (parent)": stats(parent_dcbm(arm)), "train1.15M_x0.1": stats(fdr),
                    "valpool_x1 (E7)": cell("dcbm", "1", arm), "valpool_x0.1": cell("dcbm", "0.1", arm)}
    res["DCBM_fulldata_control"] = ctl
    dc, dx = FAM["DCBM"]["dep"]
    md += ["## (iii) DCBM full-data control (parent recipe, 1.15M train split, lambda_1 x0.1 vs x1)", "",
           "| arm | fit pool, lambda_1 | clean | corrupted | − deployed clean / corr (pp) | n |", "|---|---|---|---|---|---|",
           f"| deployed head | 1.15M train, 1e-4 | {dc:.2f} | {dx:.2f} | | |"]
    for arm, d in ctl.items():
        for lab, c in d.items():
            md.append(f"| {arm} | {lab} | {f2(c['clean'])} ± {f2(c['clean_std'])} | {f2(c['corrupt'])} ± {f2(c['corrupt_std'])} | "
                      f"{f2(sub(c['clean'], dc), 1)} / {f2(sub(c['corrupt'], dx), 1)} | {c['n']} |")
    # ---- (iv) PCBM-mmL full-data control (E21, 2026-11-04; aggregate_pcbm_fulldata.py)
    import aggregate_pcbm_fulldata as apf
    blk, res["PCBM_fulldata_control"] = apf.block(cell)
    md += [""] + blk
    # ---- (v) same control, best-val-epoch selection (E21 rerun, 2026-11-07)
    blk_v, res["PCBM_fulldata_control_bestval"] = apf.block_v()
    if res["PCBM_fulldata_control_bestval"]:
        md += blk_v
    # ---- (vi) retrain K grid at the the head-protocol table tuned strength (2026-11-19, protocol_kdagger_table)
    blk_vi, res["k_grid_fixed_strength"] = k_grid_fixed()
    md += [""] + blk_vi
    md += ["", "## Reading", "", "<!-- READING -->", ""]
    (HERE / "k_sweep_tuned.json").write_text(json.dumps(res, indent=1))
    out = HERE / "k_sweep_tuned.md"
    if out.exists() and "<!-- READING -->" not in out.read_text():
        old = out.read_text().split("## Reading", 1)
        if len(old) == 2:
            md = md[:md.index("<!-- READING -->")] + [old[1].strip()]
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


def paper_rc():
    import shutil
    if shutil.which("latex"):
        return {"text.usetex": True, "font.family": "serif",
                "text.latex.preamble": r"\usepackage{lmodern}\usepackage{amsmath}",
                "axes.grid": True, "grid.alpha": 0.3, "font.size": 11, "axes.labelsize": 11,
                "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8}
    return {"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
            "axes.grid": True, "grid.alpha": 0.3, "font.size": 11, "axes.labelsize": 11,
            "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8}


def plot(name, F, R, out=None, full_word="bank") -> None:
    rows = [r for r in R["k_curve"] if "dk" in r and r["dk"]["corrupt"] is not None]
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    x = np.array([r["K_frac"] for r in rows])
    dc, dx = F["dep"]
    # tuned full bank: full at the candidate strength chosen for the full arm by rule (a)
    fa = {m: R["grid"][m]["full"]["sel_a"] for m in R["candidates"] if R["grid"][m]["full"]["sel_a"] is not None}
    mf = max(fa, key=fa.get) if fa else R["candidates"][0]
    full = R["grid"][mf]["full"]
    with mpl.rc_context(paper_rc()):
        fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.6), sharex=True)
        for ax, met, dep, lab in ((axes[0], "corrupt", dx, "corrupted (sev-3) top-1 (\\%)"),
                                  (axes[1], "clean", dc, "clean top-1 (\\%)")):
            if not mpl.rcParams["text.usetex"]:
                lab = lab.replace("\\%", "%")
            for arm, ls, mk, lb in (("dk", "-", "o", "$d_k$"), ("rand", "--", "s", "random")):
                y = np.array([r[arm][met] if r[arm][met] is not None else np.nan for r in rows])
                e = np.array([r[arm][f"{met}_std"] or 0 for r in rows])
                ax.errorbar(x, y, yerr=e, ls=ls, marker=mk, ms=3.5, lw=1.4 if arm == "dk" else 1.0,
                            color="C0" if arm == "dk" else "C7", capsize=2, label=lb)
            ax.axhline(dep, ls=":", color="k", lw=1.0, label="deployed head")
            if full[met] is not None:
                ax.axhline(full[met], ls="-.", color="C3", lw=1.0, label=f"full {full_word}, refit x{mf}")
            ax.set_xlabel("$K / K_{\\mathrm{full}}$")
            ax.set_ylabel(lab)
        axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
        fig.tight_layout()
        p = Path(out) if out is not None else FIG / f"{F['slug']}_k_sweep_tuned.pdf"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        print("saved", p)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--replot", nargs=2, metavar=("FAMILY", "OUT"), default=None,
                    help="redraw one K-sweep figure from k_sweep_tuned.json with the legend 'full set'; no re-aggregation")
    ap.add_argument("--full-word", default="set", help="legend word for --replot ('bank' reproduces the original figure)")
    args = ap.parse_args()
    if args.replot:
        fam, dest = args.replot
        plot(fam, FAM[fam], json.loads((HERE / "k_sweep_tuned.json").read_text())[fam], out=dest, full_word=args.full_word)
    else:
        main()

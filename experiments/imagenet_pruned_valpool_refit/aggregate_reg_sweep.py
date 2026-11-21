#!/usr/bin/env python
"""Aggregate the regularization-strength sweep of the val-pool refit -> reg_sweep.{md,json}.

Version 1, 2026-10-30. Per family (DCBM, LF-CBM, PCBM-mmL): strength x arm table (full,
d_k@K_sub, random@K_sub; clean / sev-3 corrupted top-1 %, 3-seed means on the full 50k test),
the deployed reference row, derived d_k - deployed and d_k - random per strength, and the
strength chosen per arm by
  (a) source-available: mean sev-3 accuracy on the corrupted TRAIN pool (reg_sweep_trainpool.jsonl,
      ImageNet train split, disjoint from the val fit pool and from test);
  (b) clean accuracy on the 10 % val-pool hold slice.
Never chosen on test. Strength mult 1 = deployed value, read from dcbm/ and family/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MULTS = ["0.1", "0.3", "1", "3", "10"]
FAM = {  # name: (key, K_sub, K_full, deployed strength label, deployed (clean, corrupt) %)
    "DCBM": ("dcbm", 400, 2048, "L1 lambda_1 = 1e-4", (69.77, 45.13)),
    "LF-CBM": ("lfcbm", 800, 4589, "GLM-SAGA elastic-net lam = 1e-4", (75.48, 53.20)),
    "PCBM-mmL": ("pcbm_mmL", 800, 4589, "GLM-SAGA elastic-net lam = 2e-4", (72.04, 49.68)),
}
BASE = {"dcbm": 1e-4, "lfcbm": 1e-4, "pcbm_mmL": 2e-4}
SEEDS = (0, 1, 2)


def sfx(m):
    return "" if m == "1" else f"_lam{m}"


def test_rows(key, m, arms):
    """{arm: [(clean, corrupt) per seed]} in fractions."""
    out = {a: [] for a in arms}
    if key == "dcbm":
        f = HERE / f"dcbm{sfx(m)}" / "eval_results.jsonl"
        if f.exists():
            seen = set()
            for r in map(json.loads, f.read_text().splitlines()):
                if r["arm"] in out and (r["arm"], r["seed"]) not in seen:
                    seen.add((r["arm"], r["seed"]))
                    out[r["arm"]].append((r["clean"], r["corrupt_mean"]))
    else:
        for a in arms:
            for s in SEEDS:
                f = HERE / f"family{sfx(m)}" / "runs" / key / f"{a}_seed{s}.json"
                if f.exists():
                    r = json.loads(f.read_text())
                    out[a].append((r["clean"], r["corrupt_sev3"]))
    return out


def sel_rows():
    f = HERE / "reg_sweep_trainpool.jsonl"
    d = {}
    if f.exists():
        for r in map(json.loads, f.read_text().splitlines()):
            d[(r["model"], r["mult"], r["arm"], r["seed"])] = r
    return d


def ms(v):
    v = np.asarray(v, dtype=float)
    return (float(100 * v.mean()), float(100 * v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)) if len(v) else None


def fmt(x, nd=2, sign=False):
    if x is None:
        return "–"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def main() -> None:
    sel = sel_rows()
    res, md = {}, ["# Regularization-strength sweep of the val-pool refit (ImageNet, CLIP ViT-B/16)", ""]
    md += ["Head refit on 90 % of the 128k val pool with each family's own regularizer; strength = mult x "
           "deployed value, mult in {0.1, 0.3, 1, 3, 10} (mult 1 = the existing val-pool refit, reused). "
           "Top-1 %, clean (full 50k test) / corrupted (sev-3 mean over ten corruptions, full 50k); 3-seed "
           "means (random = mean over three draws). Arms at the submitted K only.", "",
           "**Selection rule.** Strength is chosen per (family, arm) as the argmax of the 3-seed mean of "
           "(a) source-available: sev-3 accuracy on the corrupted TRAIN pool (ImageNet train split, 50 "
           "img/class, ten corruptions; disjoint from the val fit pool and from test), or (b) clean "
           "accuracy on the 10 % val-pool hold slice. Test is never used for selection.", ""]
    verdict = {}
    for name, (key, ksub, kfull, dlabel, (dc, dx)) in FAM.items():
        arms = ["full", f"dk{ksub}", f"rand{ksub}"]
        fam = {"K_sub": ksub, "K_full": kfull, "deployed": {"clean": dc, "corrupt": dx,
               "strength": dlabel}, "grid": {}, "selection": {}}
        for m in MULTS:
            tr = test_rows(key, m, arms)
            g = {}
            for a in arms:
                c, x = ms([t[0] for t in tr[a]]), ms([t[1] for t in tr[a]])
                sa = [sel[(key, m, a, s)] for s in SEEDS if (key, m, a, s) in sel]
                g[a] = {"clean": c and c[0], "clean_std": c and c[1], "corrupt": x and x[0],
                        "corrupt_std": x and x[1], "n": c[2] if c else 0,
                        "sel_a_trainpool_sev3": float(100 * np.mean([r["trainpool_sev3"] for r in sa])) if sa else None,
                        "sel_b_hold_clean": float(100 * np.mean([r["hold_clean"] for r in sa])) if sa else None,
                        "n_sel": len(sa)}
            dk, rd = g[f"dk{ksub}"], g[f"rand{ksub}"]
            g["derived"] = {
                "dk_minus_deployed_corrupt": None if dk["corrupt"] is None else dk["corrupt"] - dx,
                "dk_minus_deployed_clean": None if dk["clean"] is None else dk["clean"] - dc,
                "dk_minus_random_corrupt": None if None in (dk["corrupt"], rd["corrupt"]) else dk["corrupt"] - rd["corrupt"],
                "dk_minus_full_corrupt": None if None in (dk["corrupt"], g["full"]["corrupt"]) else dk["corrupt"] - g["full"]["corrupt"],
            }
            fam["grid"][m] = g
        for a in arms:
            for rule, k in (("a", "sel_a_trainpool_sev3"), ("b", "sel_b_hold_clean")):
                cand = {m: fam["grid"][m][a][k] for m in MULTS if fam["grid"][m][a][k] is not None
                        and fam["grid"][m][a]["n_sel"] == len(SEEDS)}
                if not cand:
                    fam["selection"].setdefault(a, {})[rule] = None
                    continue
                mb = max(cand, key=cand.get)
                t = fam["grid"][mb][a]
                fam["selection"].setdefault(a, {})[rule] = {
                    "mult": mb, "strength": BASE[key] * float(mb), "score": cand[mb],
                    "complete_grid": len(cand) == len(MULTS), "test_clean": t["clean"], "test_corrupt": t["corrupt"]}
        res[name] = fam

        # ---- markdown
        md += [f"## {name} (K_sub = {ksub}, K_full = {kfull}; deployed: {dlabel})", "",
               f"| strength (x deployed) | full clean / corr | d_k{ksub} clean / corr | rand{ksub} clean / corr "
               f"| d_k − deployed clean / corr (pp) | d_k − random corr (pp) | d_k − full corr (pp) |",
               "|---|---|---|---|---|---|---|",
               f"| deployed head (1.15M train) | {dc:.2f} / {dx:.2f} | | | | | |"]
        for m in MULTS:
            g = fam["grid"][m]
            cell = lambda a: f"{fmt(g[a]['clean'])} / {fmt(g[a]['corrupt'])}" + ("" if g[a]["n"] in (0, 3) else f" (n={g[a]['n']})")
            d = g["derived"]
            md.append(f"| {BASE[key] * float(m):.0e} (x{m}) | {cell('full')} | {cell(arms[1])} | {cell(arms[2])} | "
                      f"{fmt(d['dk_minus_deployed_clean'], sign=True)} / **{fmt(d['dk_minus_deployed_corrupt'], sign=True)}** | "
                      f"**{fmt(d['dk_minus_random_corrupt'], sign=True)}** | {fmt(d['dk_minus_full_corrupt'], sign=True)} |")
        md += ["", "Selection metrics (3-seed mean %, a = corrupted train pool sev-3 / b = clean hold) and chosen strength:", "",
               "| arm | " + " | ".join(f"x{m} a / b" for m in MULTS) + " | chosen (a) → test clean / corr | chosen (b) → test clean / corr |",
               "|---|" + "---|" * (len(MULTS) + 2)]
        for a in arms:
            cells = [f"{fmt(fam['grid'][m][a]['sel_a_trainpool_sev3'])} / {fmt(fam['grid'][m][a]['sel_b_hold_clean'])}" for m in MULTS]
            ch = []
            for rule in ("a", "b"):
                s = fam["selection"][a][rule]
                ch.append("–" if s is None else f"x{s['mult']} → {fmt(s['test_clean'])} / {fmt(s['test_corrupt'])}"
                          + ("" if s["complete_grid"] else " (partial grid)"))
            md.append(f"| {a} | " + " | ".join(cells) + f" | {ch[0]} | {ch[1]} |")
        # verdict inputs
        wins = [m for m in MULTS if fam["grid"][m][arms[1]]["corrupt"] is not None
                and fam["grid"][m][arms[1]]["corrupt"] > dx and fam["grid"][m][arms[1]]["clean"] >= dc - 0.5]
        dr = [fam["grid"][m]["derived"]["dk_minus_random_corrupt"] for m in MULTS]
        dd = [fam["grid"][m]["derived"]["dk_minus_deployed_corrupt"] for m in MULTS]
        verdict[name] = {"beats_deployed_within_0.5pp_clean": wins,
                         "best_dk_minus_deployed_corrupt": max([x for x in dd if x is not None], default=None),
                         "dk_minus_random_range": [min([x for x in dr if x is not None], default=None),
                                                   max([x for x in dr if x is not None], default=None)]}
        md.append("")
    res["verdict"] = verdict
    missing = [f"{n} x{m}" for n, f in res.items() if n != "verdict" for m in MULTS
               if any(f["grid"][m][a]["n"] < 3 for a in f["grid"][m] if a != "derived")]
    res["incomplete_cells"] = missing
    md += ["## Reading", "", "<!-- READING -->", ""]
    if missing:
        md += [f"Incomplete (fewer than 3 seeds): {', '.join(missing)}.", ""]
    (HERE / "reg_sweep.json").write_text(json.dumps(res, indent=1))
    out = HERE / "reg_sweep.md"
    # keep a hand-written Reading paragraph across re-runs
    if out.exists() and "<!-- READING -->" not in out.read_text():
        old = out.read_text().split("## Reading", 1)
        if len(old) == 2:
            md = md[:md.index("<!-- READING -->")] + [old[1].strip()]
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()

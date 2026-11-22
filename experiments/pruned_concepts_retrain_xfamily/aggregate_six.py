#!/usr/bin/env python
"""Six-family view (outline E1 + E2): gate, d_k vs random vs deployed over K, LOCO rows, figures.

Inputs (read-only):
  CUB DCBM / LF / PCBM          results/cub/<fam>/  (run.py)
  CUB + ImageNet CFM / SALF / SL results/<ds>/<fam>/ (run_feature.py)
  ImageNet DCBM                 imagenet_pruned_bank_deployed_retrain/eval_results.jsonl
  ImageNet LF-CBM / PCBM-mmL    imagenet_pruned_concepts_family_retrain/runs/<fam>/
  ImageNet deployed (parents)   post_hoc_adaptation_xfamily/recovery/imagenet/<fam>.json (b0)
Outputs: results/six_family/{gate,over_k,transfer}.csv, summary.json["six_family"] (other keys kept),
figures/<ds>_dk_vs_random_six_families.pdf. CIs = paired image bootstrap on per-image correctness
averaged over seeds and the 10 sev-3 cells (only where per-image correctness exists; ImageNet parent
families: seed std). Version 1, 2026-10-30.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
C6 = yaml.safe_load((HERE / "config_six.yaml").read_text())
C3 = yaml.safe_load((HERE / "config.yaml").read_text())
CORRS, SEV, SEEDS = C6["corruptions"], C6["headline_severity"], C6["seeds"]
S3 = [f"{c}_s{SEV}" for c in CORRS]
NAMES = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "pcbm_mmL": "PCBM-mmL", "cfm": "CFM",
         "salfcbm": "SALF-CBM", "slcbm": "SL-CBM"}
ORDER = {"cub": ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"],
         "imagenet": ["dcbm", "lfcbm", "pcbm_mmL", "cfm", "salfcbm"]}
DEP_SEED = {("cub", "dcbm"): 0, ("cub", "lfcbm"): 2, ("cub", "pcbm"): 2}


def unpack(npz):
    n = int(npz["n"])
    return {k: np.unpackbits(npz[k])[:n].astype(bool) for k in npz.files if k != "n"}


def local(ds, fam):
    """Runs + deployed from results/<ds>/<fam> (run.py / run_feature.py format)."""
    o = HERE / "results" / ds / fam
    if not (o / "deployed.json").exists():
        return None
    dep = json.loads((o / "deployed.json").read_text())
    dep = {"clean": dep["cells"]["clean"], **{k: dep["cells"][k] for k in S3},
           "correct": unpack(np.load(o / "deployed.correct.npz"))}
    runs = {}
    for p in sorted((o / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        runs[(r["arm"], r["seed"])] = {"clean": r["cells"]["clean"], **{k: r["cells"][k] for k in S3},
                                       "K": r["K"], "correct": unpack(np.load(p.with_suffix("").as_posix() + ".correct.npz"))}
    if ds == "cub" and fam in C3["datasets"]["cub"]["families"]:
        fc = C3["datasets"]["cub"]["families"][fam]
        # 2026-11-20: + ks_dense K whose dkd + ten LOCO arms exist for all seeds (CUB LF-CBM K*=206);
        # dense K with dk/rand only stay out, so the other families' rows are unchanged.
        full = lambda a: all((a, s) in runs for s in SEEDS)  # noqa: E731
        dense = [K for K in fc.get("ks_dense", []) if full(f"dkd{K}") and all(full(f"loco_{c}_{K}") for c in CORRS)]
        K_full, ks = fc["K_full"], sorted(set(fc["ks"]) | set(dense))
        loco_ks = ks
    else:
        meta = json.loads((o / "dk_meta.json").read_text())
        K_full, ks = meta["n_live"], C6["datasets"][ds]["families"][fam]["ks"]
        loco_ks = ks[-C6["loco_ks"]:]
    return {"runs": runs, "dep": dep, "K_full": K_full, "ks": ks, "loco_ks": loco_ks}


def imagenet_parent(fam):
    import aggregate_imagenet as ai
    raw = ai.load_runs(fam)
    runs = {k: {"clean": v["clean"], **{f"{c}_s{SEV}": v[c] for c in CORRS}} for k, v in raw.items()}
    d = ai.deployed({"dcbm": "dcbm", "lfcbm": "lfcbm", "pcbm_mmL": "pcbm"}[fam])
    dep = {"clean": d["clean"], **{f"{c}_s{SEV}": d[c] for c in CORRS}}
    if fam == "dcbm":
        K_full = 2048
        ks = [50, 100, 200, 400, 800, 1200, 1600]
    else:
        K_full = json.loads((EXP / f"imagenet_pruned_concepts_family_retrain/runs/{fam}/full_seed0.json").read_text())["K"]
        ks = list(range(400, 4001, 400))
    return {"runs": runs, "dep": dep, "K_full": K_full, "ks": ks, "loco_ks": []}


def load(ds, fam):
    if ds == "imagenet" and fam in ("dcbm", "lfcbm", "pcbm_mmL"):
        return imagenet_parent(fam)
    return local(ds, fam)


def sev3(r):
    return 100 * np.mean([r[k] for k in S3])


def arm_mean(runs, arm, key="sev3", seeds=None):
    v = [(sev3(runs[(arm, s)]) if key == "sev3" else 100 * runs[(arm, s)][key])
         for s in (seeds or SEEDS) if (arm, s) in runs]
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"), len(v)) if v else (np.nan, np.nan, 0)


def stack(runs, arm):
    """Per-image correctness averaged over available seeds and the 10 sev-3 cells (None if absent)."""
    v = [runs[(arm, s)]["correct"] for s in SEEDS if (arm, s) in runs and "correct" in runs[(arm, s)]]
    if not v:
        return None
    return np.mean([np.mean([c[k] for k in S3], axis=0) for c in v], axis=0)


def boot(d, n=C6["bootstrap"]["n"], seed=C6["bootstrap"]["seed"]):
    rng = np.random.default_rng(seed)
    N = len(d)
    bs = [d[rng.integers(0, N, N)].mean() for _ in range(n)]
    return [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]


def gate_row(ds, fam, D):
    dep_c = 100 * D["dep"]["clean"]
    full = {s: 100 * D["runs"][("full", s)]["clean"] for s in SEEDS if ("full", s) in D["runs"]}
    if not full:
        return None
    ds_seed = DEP_SEED.get((ds, fam), C6["datasets"].get(ds, {}).get("families", {}).get(fam, {}).get("deployed_seed"))
    if ds == "imagenet" and fam == "dcbm":
        ds_seed = None
    same = full.get(ds_seed) if ds_seed is not None else None
    m = float(np.mean(list(full.values())))
    gap = (same - dep_c) if same is not None else (m - dep_c)
    return {"dataset": ds, "family": NAMES[fam], "K_full": D["K_full"], "deployed_clean": dep_c,
            **{f"full_s{s}": v for s, v in full.items()}, "full_mean": m,
            "gap_pp": gap, "gap_basis": f"same seed (s{ds_seed})" if same is not None else "seed mean",
            "deployed_sev3": sev3(D["dep"]), "full_sev3": arm_mean(D["runs"], "full")[0],
            "pass": bool(abs(gap) <= C6["gate_pp"])}


def over_k(ds, fam, D, gate):
    rows = []
    dep_stack = np.mean([D["dep"]["correct"][k] for k in S3], axis=0) if "correct" in D["dep"] else None
    for K in D["ks"]:
        r = {"dataset": ds, "family": NAMES[fam], "K": K, "frac": K / D["K_full"],
             "deployed_sev3": sev3(D["dep"]), "deployed_clean": 100 * D["dep"]["clean"],
             "gate_pass": gate["pass"] if gate else None}
        for a in ("dk", "rand"):
            r[f"{a}_sev3"], r[f"{a}_sev3_std"], r[f"{a}_n"] = arm_mean(D["runs"], f"{a}{K}")
            r[f"{a}_clean"] = arm_mean(D["runs"], f"{a}{K}", "clean")[0]
        if not r["dk_n"]:
            continue
        r["dk_minus_dep"] = r["dk_sev3"] - r["deployed_sev3"]
        r["dk_minus_rand"] = r["dk_sev3"] - r["rand_sev3"]
        sd, sr = stack(D["runs"], f"dk{K}"), stack(D["runs"], f"rand{K}")
        if sd is not None and dep_stack is not None:
            r["dk_minus_dep_ci"] = boot(sd - dep_stack)
        if sd is not None and sr is not None:
            r["dk_minus_rand_ci"] = boot(sd - sr)
        rows.append(r)
    if rows:                                            # plateau: K within 0.5 pp of the best d_k sev-3
        best = max(rows, key=lambda x: x["dk_sev3"])
        for x in rows:
            x["is_best"] = x is best
            x["on_plateau"] = bool(best["dk_sev3"] - x["dk_sev3"] <= 0.5)
    return rows


def transfer(ds, fam, D):
    out = []
    dep_stack = np.mean([D["dep"]["correct"][k] for k in S3], axis=0)
    for K in D["loco_ks"]:
        arms = {"loco": [f"loco_{c}_{K}" for c in CORRS]}
        if not all(any((a, s) in D["runs"] for s in SEEDS) for a in arms["loco"]):
            continue
        per_c = {}
        for name, arm in (("full", "full"), ("dkd", f"dkd{K}"), ("dk", f"dk{K}"), ("rand", f"rand{K}")):
            per_c[name] = [arm_mean(D["runs"], arm, f"{c}_s{SEV}")[0] for c in CORRS]
        per_c["loco"] = [arm_mean(D["runs"], f"loco_{c}_{K}", f"{c}_s{SEV}")[0] for c in CORRS]
        per_c["deployed"] = [100 * D["dep"][f"{c}_s{SEV}"] for c in CORRS]
        r = {"dataset": ds, "family": NAMES[fam], "K": K, **{k: float(np.mean(v)) for k, v in per_c.items()},
             "loco_gt_deployed_of10": int(np.sum(np.array(per_c["loco"]) > np.array(per_c["deployed"]))),
             "loco_gt_rand_of10": int(np.sum(np.array(per_c["loco"]) > np.array(per_c["rand"])))}
        loco_img = []                                    # per image: LOCO head for c scored on c, mean over c
        for c in CORRS:
            v = [D["runs"][(f"loco_{c}_{K}", s)]["correct"][f"{c}_s{SEV}"] for s in SEEDS if (f"loco_{c}_{K}", s) in D["runs"]]
            loco_img.append(np.mean(v, axis=0))
        loco_img = np.mean(loco_img, axis=0)
        for name, ref in (("deployed", dep_stack), ("rand", stack(D["runs"], f"rand{K}")),
                          ("dkd", stack(D["runs"], f"dkd{K}"))):
            if ref is not None:
                r[f"loco_minus_{name}"] = 100 * float((loco_img - ref).mean())
                r[f"loco_minus_{name}_ci"] = boot(loco_img - ref)
        r["loco_seeds"] = sorted({s for (a, s) in D["runs"] if a.startswith("loco_") and a.endswith(f"_{K}")})
        out.append(r)
    return out


def thesis_rc():
    import shutil
    if shutil.which("latex"):
        return {"text.usetex": True, "font.family": "serif", "text.latex.preamble": r"\usepackage{lmodern}"}
    return {"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix"}


def figure(ds, fams, data, gates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rc = {**thesis_rc(), "axes.grid": True, "grid.alpha": 0.3, "axes.labelsize": 11, "xtick.labelsize": 9,
          "ytick.labelsize": 9, "legend.fontsize": 8}
    with plt.rc_context(rc):
        n = len(fams)
        ncol = 3
        nrow = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(6.0, 2.0 * nrow + 0.2), sharex=True, squeeze=False)
        for ax, fam in zip(axes.flat, fams):
            D = data[fam]
            ks = [K for K in D["ks"] if arm_mean(D["runs"], f"dk{K}")[2]]
            x = np.array(ks) / D["K_full"]
            for a, ls, mk, col in (("dk", "-", "o", "C0"), ("rand", "--", "s", "0.45")):
                m = np.array([arm_mean(D["runs"], f"{a}{K}")[0] for K in ks])
                s = np.array([arm_mean(D["runs"], f"{a}{K}")[1] for K in ks])
                ax.plot(x, m, ls=ls, marker=mk, ms=3, color=col, lw=1.2,
                        label=r"$d_k$-pruned" if a == "dk" else "random")
                if np.isfinite(s).any():
                    ax.fill_between(x, m - np.nan_to_num(s), m + np.nan_to_num(s), color=col, alpha=0.15, lw=0)
            ax.axhline(sev3(D["dep"]), color="C3", lw=1.0, ls=":", label="deployed (full bank)")
            g = gates.get(fam)
            tag = NAMES[fam] + ("" if (g is None or g["pass"]) else r" (gate fail)")
            ax.set_title(tag, fontsize=9)
            ax.set_xlim(0, 1.0)
        for ax in axes.flat[n:]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel(r"$K / K_{\mathrm{full}}$")
        for ax in axes[:, 0]:
            ax.set_ylabel("sev-3 acc. (\\%)" if rc.get("text.usetex") else "sev-3 acc. (%)")
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), frameon=False)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        (HERE / "figures").mkdir(exist_ok=True)
        p = HERE / "figures" / f"{ds}_dk_vs_random_six_families.pdf"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        print(f"wrote {p}")


def main():
    G, O, T = [], [], []
    for ds, fams in ORDER.items():
        data, gates, have = {}, {}, []
        for fam in fams:
            try:
                D = load(ds, fam)
            except FileNotFoundError as e:
                print(f"[{ds}/{fam}] missing {e}")
                D = None
            if D is None or not D["runs"]:
                print(f"[{ds}/{fam}] no runs yet")
                continue
            data[fam] = D
            have.append(fam)
            g = gate_row(ds, fam, D)
            if g:
                G.append(g)
                gates[fam] = g
            O += over_k(ds, fam, D, g)
            if "correct" in D["dep"]:
                T += transfer(ds, fam, D)
        if have:
            figure(ds, have, data, gates)
    out = HERE / "results" / "six_family"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    for name, rows in (("gate", G), ("over_k", O), ("transfer", T)):
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.round(2).to_string(index=False)}")
    sj = HERE / "summary.json"
    s = json.loads(sj.read_text()) if sj.exists() else {}
    s["six_family"] = {"gate": G, "over_k": O, "transfer": T,
                       "note": "aggregate_six.py; CUB DCBM/LF/PCBM from run.py, feature families from run_feature.py"}
    sj.write_text(json.dumps(s, indent=1, default=float))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Aggregate E18 (protocol table) + E19 (strength sweep) into summary.md / summary.json.

Version 1, 2026-11-04. Reads results/<fam>/{zero,l2,reg}/..., run C's results/cub/over_k.csv,
gate.csv and runs/*.json (retrain rows) and the deployed references of config.yaml. Any existing
'## Reading' section of summary.md is preserved verbatim.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
RES = HERE / "results"
RUNC = REPO / "experiments/pruned_concepts_retrain_xfamily/results/cub"
NAME = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM (112 CUB-attribute CAVs)"}
GATE = CFG["gate_pp"]


def pct(x):
    return 100.0 * float(x)


def load_dir(d: Path, extra=None):
    rows = []
    for p in sorted(d.rglob("*.json")):
        r = json.loads(p.read_text())
        rows.append({k: r.get(k) for k in ("family", "arm", "seed", "K", "C", "mult", "n_iter", "converged",
                                           "sel_a_hold_sev3", "sel_b_hold_clean", "sel_a_train_sev3",
                                           "sel_b_val_clean", "clean", "corrupt_sev3")})
    df = pd.DataFrame(rows)
    if len(df):
        df["clean"] = df["clean"] * 100
        df["corrupt_sev3"] = df["corrupt_sev3"] * 100
        df["kind"] = df["arm"].str.extract(r"^([a-z]+)")[0]
    return df


def f(v, sign=False, nd=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def cc(pair, sign=False):
    return f"{f(pair[0], sign)} / {f(pair[1], sign)}" if pair is not None else "–"


def sub(a, b):
    if a is None or b is None:
        return None
    return (a[0] - b[0], a[1] - b[1])


def mean_pair(df):
    if df is None or not len(df):
        return None
    return (df["clean"].mean(), df["corrupt_sev3"].mean())


# ------------------------------------------------------------------ retrain rows (run C)
def runc_rows(fam):
    rows = [json.loads(p.read_text()) for p in (RUNC / fam / "runs").glob("*.json")]
    df = pd.DataFrame([{"arm": r["arm"], "seed": r["seed"], "clean": 100 * r["clean"],
                        "corrupt_sev3": 100 * r["corrupt_sev3"]} for r in rows])
    return df


# ------------------------------------------------------------------ E18
def e18(fam, md, out):
    fc = CFG["families"][fam]
    dep = tuple(CFG["deployed"][fam])
    z = load_dir(RES / fam / "zero")
    l2 = load_dir(RES / fam / "l2")
    rc = runc_rows(fam)
    if not len(l2) or not len(z):
        md.append(f"_{NAME[fam]}: E18 cells missing._\n")
        return {}
    Cs = CFG["l2"]["Cs"]

    def l2_sel(arm_kind, K, rule):
        """C chosen per (family, arm, K) by rule a/b on the mean over draws; returns (C, test pair)."""
        arm = "full" if arm_kind == "full" else f"{arm_kind}{K}"
        g = l2[l2.arm == arm]
        col = "sel_a_hold_sev3" if rule == "a" else "sel_b_hold_clean"
        m = g.groupby("C")[col].mean()
        if not len(m):
            return None, None
        C = float(m.idxmax())
        return C, mean_pair(g[g.C == C])

    def l2_at(arm, C):
        return mean_pair(l2[(l2.arm == arm) & (np.isclose(l2.C, C))])

    def zero_at(arm):
        return mean_pair(z[z.arm == arm])

    def rc_at(arm):
        return mean_pair(rc[rc.arm == arm])

    full = {"deployed head": dep, "zero-out": zero_at("full"), "L2 refit, C = 1": l2_at("full", 1.0),
            "L2 refit, C (a)": l2_sel("full", None, "a")[1], "L2 refit, C (b)": l2_sel("full", None, "b")[1],
            "retrain (family recipe)": rc_at("full")}
    rec = {"full": {k: v for k, v in full.items()}, "K": {}, "chosen_C": {}}
    rec["chosen_C"]["full"] = {"a": l2_sel("full", None, "a")[0], "b": l2_sel("full", None, "b")[0]}
    md += [f"### {NAME[fam]} (K_full = {fc['K_full']}; deployed {dep[0]:.2f} / {dep[1]:.2f})", "",
           "| protocol | K | full bank | d_k | random | d_k − deployed | d_k − same-protocol full | d_k − random | gate (full within 0.5 pp clean of deployed) |",
           "|---|---|---|---|---|---|---|---|---|",
           f"| deployed head | {fc['K_full']} | {cc(dep)} | | | | | | |"]
    for proto in ("zero-out", "L2 refit, C = 1", "L2 refit, C (a)", "L2 refit, C (b)", "retrain (family recipe)"):
        fb = full[proto]
        gate = None if fb is None else abs(fb[0] - dep[0]) <= GATE
        for K in fc["ks"]:
            if proto == "zero-out":
                d, r = zero_at(f"dk{K}"), zero_at(f"rand{K}")
                cd = cr = None
            elif proto == "L2 refit, C = 1":
                d, r = l2_at(f"dk{K}", 1.0), l2_at(f"rand{K}", 1.0)
                cd = cr = 1.0
            elif proto.startswith("L2 refit, C ("):
                rule = proto[-2]
                cd, d = l2_sel("dk", K, rule)
                cr, r = l2_sel("rand", K, rule)
                rec["chosen_C"].setdefault(f"K{K}", {})[rule] = {"dk": cd, "rand": cr}
            else:
                d, r = rc_at(f"dk{K}"), rc_at(f"rand{K}")
                cd = cr = None
            lab = proto if cd is None or proto == "L2 refit, C = 1" else f"{proto} [d_k C {cd if cd is not None else '–'}, rand C {cr if cr is not None else '–'}]"
            md.append(f"| {lab} | {K} | {cc(fb)} | {cc(d)} | {cc(r)} | {cc(sub(d, dep), True)} | "
                      f"{cc(sub(d, fb), True)} | {cc(sub(d, r), True)} | "
                      f"{'–' if gate is None else ('pass' if gate else 'fail')} ({f(fb[0] - dep[0], True) if fb else '–'}) |")
            rec["K"].setdefault(str(K), {})[proto] = {"dk": d, "rand": r, "full": fb, "C_dk": cd, "C_rand": cr}
    md.append("")
    md.append("L2 fits not converged at max_iter 2000: "
              f"{int((~l2.converged.astype(bool)).sum())} of {len(l2)}; n_iter range "
              f"{int(l2.n_iter.min())}-{int(l2.n_iter.max())}.\n")
    # C table
    md += ["Selection metric per C (L2 refit; a = sev-3 accuracy on the corrupted hold 10 %, b = clean hold; "
           "random = mean over three draws):", "",
           "| arm | " + " | ".join(f"C {c:g} a / b" for c in Cs) + " | chosen (a) | chosen (b) |",
           "|---|" + "---|" * (len(Cs) + 2)]
    for arm in ["full"] + [f"{k}{K}" for K in fc["ks"] for k in ("dk", "rand")]:
        g = l2[l2.arm == arm].groupby("C")[["sel_a_hold_sev3", "sel_b_hold_clean"]].mean() * 100
        if not len(g):
            continue
        ca, cb = g["sel_a_hold_sev3"].idxmax(), g["sel_b_hold_clean"].idxmax()
        md.append(f"| {arm} | " + " | ".join(
            f"{g.loc[c, 'sel_a_hold_sev3']:.2f} / {g.loc[c, 'sel_b_hold_clean']:.2f}" if c in g.index else "–"
            for c in Cs) + f" | C {ca:g} | C {cb:g} |")
    md.append("")
    out[fam] = rec
    return rec


def compact(recs, md):
    md += ["### Compact view at K = 256 (DCBM) / 164 (LF-CBM) / 84 (PCBM)", "",
           "Top-1 %, clean / corrupted. Mirrors `experiments/imagenet_pruned_valpool_refit/comparison.md`.", ""]
    protos = ["L2 refit, C = 1", "L2 refit, C (a)", "zero-out", "retrain (family recipe)"]
    for fam, rec in recs.items():
        if not rec:
            continue
        K = str(CFG["families"][fam]["k_reg"])
        dep = tuple(CFG["deployed"][fam])
        md += [f"**{NAME[fam]}, K = {K}**", "", "| | " + " | ".join(protos) + " |", "|---|" + "---|" * len(protos)]
        R = {p: rec["K"][K][p] for p in protos}
        md.append("| deployed full bank | " + " | ".join(cc(dep) for _ in protos) + " |")
        md.append("| full bank | " + " | ".join(cc(R[p]["full"]) for p in protos) + " |")
        md.append(f"| d_k K={K} | " + " | ".join(cc(R[p]["dk"]) for p in protos) + " |")
        md.append(f"| random K={K} | " + " | ".join(cc(R[p]["rand"]) for p in protos) + " |")
        for lab, fn in (("d_k − random (corr, pp)", lambda r: sub(r["dk"], r["rand"])),
                        ("d_k − deployed (corr, pp)", lambda r: sub(r["dk"], dep)),
                        ("d_k − same-protocol full bank (corr, pp)", lambda r: sub(r["dk"], r["full"]))):
            md.append(f"| **{lab}** | " + " | ".join(
                f(fn(R[p])[1], True) if fn(R[p]) else "–" for p in protos) + " |")
        md.append("")


# ------------------------------------------------------------------ E19
def e19(fam, md, out):
    fc = CFG["families"][fam]
    dep = tuple(CFG["deployed"][fam])
    reg = load_dir(RES / fam / "reg")
    if not len(reg):
        md.append(f"_{NAME[fam]}: E19 cells missing._\n")
        return {}
    K = fc["k_reg"]
    arms = ["full", f"dk{K}", f"rand{K}"]
    rc = runc_rows(fam)
    base = {"dcbm": 1e-4, "lfcbm": 2e-4, "pcbm": 2e-4}[fam]
    # rerun of mult 1 vs run C (consistency)
    r1 = reg[np.isclose(reg.mult, 1.0)].merge(rc, on=["arm", "seed"], suffixes=("", "_runc"))
    dev1 = float(np.abs(r1[["clean", "corrupt_sev3"]].values - r1[["clean_runc", "corrupt_sev3_runc"]].values).max()) \
        if len(r1) else float("nan")
    mults = sorted(reg.mult.unique())
    G = reg[reg.arm.isin(arms)].groupby(["arm", "mult"])
    agg = G.agg(clean=("clean", "mean"), corr=("corrupt_sev3", "mean"), corr_sd=("corrupt_sev3", "std"),
                clean_sd=("clean", "std"), a=("sel_a_train_sev3", "mean"), b=("sel_b_val_clean", "mean"),
                n=("seed", "count")).reset_index()
    A = {(r.arm, r.mult): r for r in agg.itertuples()}
    key = "lambda_1" if fam == "dcbm" else "lam"
    md += [f"### {NAME[fam]} (K = {K}, K_full = {fc['K_full']}; deployed {dep[0]:.2f} / {dep[1]:.2f}, "
           f"{'Adam + L1' if fam == 'dcbm' else 'GLM-SAGA'} {key} = {base:g})", "",
           "| strength (x deployed) | full | d_k | random | d_k − deployed | d_k − random corr | d_k − full corr | sel (a) full / d_k / rand | sel (b) full / d_k / rand |",
           "|---|---|---|---|---|---|---|---|---|"]

    def P(arm, m):
        r = A.get((arm, m))
        return None if r is None else (r.clean, r.corr)

    for m in mults:
        fb, d, r = P("full", m), P(f"dk{K}", m), P(f"rand{K}", m)
        sa = " / ".join(f(100 * A[(a, m)].a) if (a, m) in A else "–" for a in arms)
        sb = " / ".join(f(100 * A[(a, m)].b) if (a, m) in A else "–" for a in arms)
        dd = sub(d, dep)
        md.append(f"| {base * m:.0e} (x{m:g}) | {cc(fb)} | {cc(d)} | {cc(r)} | "
                  f"{f(dd[0], True) if dd else '–'} / **{f(dd[1], True) if dd else '–'}** | "
                  f"{f(sub(d, r)[1], True) if d and r else '–'} | {f(sub(d, fb)[1], True) if d and fb else '–'} | "
                  f"{sa} | {sb} |")
    chosen = {}
    for arm in arms:
        g = agg[agg.arm == arm]
        if not len(g):
            continue
        chosen[arm] = {"a": float(g.loc[g.a.idxmax(), "mult"]), "b": float(g.loc[g.b.idxmax(), "mult"])}
    md += ["", "Chosen strength, rule (a) / (b): " + "; ".join(
        f"{a} x{c['a']:g} / x{c['b']:g}" for a, c in chosen.items()),
        f"Seed std at the chosen strength (a), corrupted: " + ", ".join(
            f"{a} ±{A[(a, c['a'])].corr_sd:.2f}" for a, c in chosen.items() if (a, c["a"]) in A),
        f"x1 rerun vs run C test numbers: max |diff| {dev1:.3f} pp over {len(r1)} cells.", ""]
    # decomposition at d_k's (a) strength and at x1
    md += ["Decomposition (clean / corrupted, pp): regularizer = own full − deployed; pruning = d_k − own full.", "",
           "| strength | full | d_k | d_k − deployed | regularizer: full − deployed | pruning: d_k − full | d_k − random |",
           "|---|---|---|---|---|---|---|"]
    ms = [1.0]
    if f"dk{K}" in chosen:
        ms = [1.0] + [m for m in {chosen[f"dk{K}"]["a"], chosen[f"dk{K}"]["b"]} if m != 1.0]
    for m in ms:
        fb, d, r = P("full", m), P(f"dk{K}", m), P(f"rand{K}", m)
        tag = "x1 (run C)" if m == 1.0 else f"x{m:g}" + (" (a)" if chosen.get(f"dk{K}", {}).get("a") == m else "") \
            + (" (b)" if chosen.get(f"dk{K}", {}).get("b") == m else "")
        md.append(f"| {tag} | {cc(fb)} | {cc(d)} | {cc(sub(d, dep), True)} | {cc(sub(fb, dep), True)} | "
                  f"{cc(sub(d, fb), True)} | {cc(sub(d, r), True)} |")
    md.append("")
    rec = {"chosen": chosen, "x1_vs_runC_max_pp": dev1,
           "table": [{"arm": r.arm, "mult": r.mult, "clean": r.clean, "corrupt_sev3": r.corr,
                      "corrupt_sd": r.corr_sd, "sel_a": r.a, "sel_b": r.b, "n": r.n} for r in agg.itertuples()]}
    # DCBM K curve
    if fam == "dcbm" and CFG["reg"]["dcbm_kcurve"].get("mult") is not None:
        m = float(CFG["reg"]["dcbm_kcurve"]["mult"])
        kk = sorted(set(CFG["reg"]["dcbm_kcurve"]["ks"]) | {K})
        G2 = reg[np.isclose(reg.mult, m)].groupby("arm")[["clean", "corrupt_sev3"]].mean()
        p = lambda a: tuple(G2.loc[a]) if a in G2.index else None  # noqa: E731
        fb = p("full")
        md += [f"DCBM K curve at x{m:g}:", "",
               "| K (K/K_full) | d_k | random | full bank @x | d_k − deployed | pruning: d_k − full | reg: full − deployed | d_k − random | beats deployed, ≤ 0.5 pp clean cost |",
               "|---|---|---|---|---|---|---|---|---|"]
        rec["kcurve"] = {}
        for Kc in kk:
            d, r = p(f"dk{Kc}"), p(f"rand{Kc}")
            dd = sub(d, dep)
            beat = None if dd is None else (dd[1] > 0 and dd[0] >= -0.5)
            md.append(f"| {Kc} ({Kc / fc['K_full']:.2f}) | {cc(d)} | {cc(r)} | {cc(fb)} | {cc(dd, True)} | "
                      f"{cc(sub(d, fb), True)} | {cc(sub(fb, dep), True)} | {cc(sub(d, r), True)} | "
                      f"{'–' if beat is None else ('yes' if beat else 'no')} |")
            rec["kcurve"][Kc] = {"dk": d, "rand": r, "full": fb}
        md.append("")
    out[fam] = rec
    return rec


def main():
    md = ["# CUB pruned-head protocols (E18) and family-penalty strength sweep (E19)", "",
          "CUB, CLIP ViT-B/16. Top-1 %, clean (5,794 test) / corrupted (severity-3 mean over ten corruptions); "
          "derived columns in pp. Random = mean over three draws; d_k and full = 3-seed mean where seeds exist "
          "(L2 / zero-out: seed-free, one fit). Subsets = run C keep_ids. Test is never used for selection.", "",
          "## E18 Protocol table (zero-out, L2 refit with C swept, family-recipe retrain)", ""]
    out18, out19 = {}, {}
    recs = {fam: e18(fam, md, out18) for fam in CFG["families"]}
    compact(recs, md)
    md += ["## E19 Strength sweep of the family penalty (full CUB train, run C recipe, strength = mult x deployed)", "",
           "Selection (a) = sev-3 accuracy on the 5,394 corrupted-train z (corrupted copies of the fit images); "
           "(b) = clean accuracy on the 600-image CUB val. 3-seed means.", ""]
    for fam in CFG["families"]:
        e19(fam, md, out19)
    old = (HERE / "summary.md").read_text() if (HERE / "summary.md").exists() else ""
    if "## Reading" in old:
        md += ["", old[old.index("## Reading"):].rstrip(), ""]
    (HERE / "summary.md").write_text("\n".join(md) + "\n")
    (HERE / "summary.json").write_text(json.dumps({"E18": out18, "E19": out19}, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()

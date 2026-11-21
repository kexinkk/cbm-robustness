#!/usr/bin/env python
"""Per-protocol best size K-dagger for the head protocols of the head-protocol table of the paper.

Version 1, 2026-11-19. CPU, reads finished cells only (no fitting). For every (dataset, protocol,
model) it collects the d_k arm (CUB PCBM: relative shift d~_k, arm prefix dkn; ImageNet L2 C = 1 DCBM:
the submitted dk_hold3 ranking) and the random arm (mean of three draws) over that protocol's own K grid,
the protocol's full-set head (gate) and the deployed head, then picks

  K-dagger   = argmax_{K < K_full} corrupted (sev-3) gain over deployed  s.t.  clean >= deployed - 0.5 pp
               (no K within budget: the K with the smallest clean loss, flagged)
  K-dagger'  = same with a 1.0 pp budget;   K_max = unconstrained argmax of the corrupted gain.
Ties go to the smaller K. Gate = full-set head - deployed (clean / corrupted, pp), as in the head-protocol table.

Before anything is written it re-derives every existing the head-protocol table cell (gate and gain at K* of each
model) from the same readers and prints the check against the numbers parsed from the chapter .tex
(read-only). Outputs: results/kdagger_table.{csv,md}, results/tab_rq2_protocolgate_kdagger.tex.

    python experiments/protocol_kdagger_table/build_table.py
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXP = REPO / "experiments"
OUT = HERE / "results"
VP = EXP / "imagenet_pruned_valpool_refit"
ZS = EXP / "dk_zero_out_sweep/results"
CUBP = EXP / "cub_pruned_head_protocols/results"
RUNC = EXP / "pruned_concepts_retrain_xfamily/results/cub"
TEX = Path(os.environ["KDAGGER_CHECK_TEX"]) if os.environ.get("KDAGGER_CHECK_TEX") else None  # optional: a .tex holding tab:rq2:protocolgate to re-derive
MODELS = ["DCBM", "LF-CBM", "PCBM"]
SEEDS = (0, 1, 2)

# Deployed heads: the numbers the head-protocol table is computed against (chapter source comment; ImageNet PCBM =
# the registered head 72.12 / 49.72). CUB: the two-decimal references of cub_pruned_head_protocols/config.yaml
# (75.75 / 35.10, 75.13 / 39.65, 77.67 / 50.80), which the E18 table and the head-protocol table use; run C deployed.json
# agrees to < 0.005 pp (exact values in the CSV column deployed_exact_*).
IMN = {  # model: key, K_full, K*, deployed (clean, corr) %
    "DCBM": dict(key="dcbm", l2key="dcbm", K_full=2048, K_star=1200, dep=(69.77, 45.13)),
    "LF-CBM": dict(key="lfcbm", l2key="lfcbm", K_full=4589, K_star=3600, dep=(75.48, 53.20)),
    "PCBM": dict(key="pcbm_mmL", l2key="pcbm", K_full=4589, K_star=4000, dep=(72.12, 49.72)),
}
CUB = {
    "DCBM": dict(key="dcbm", K_full=1024, K_star=128, rank="dk"),
    "LF-CBM": dict(key="lfcbm", K_full=329, K_star=164, rank="dk"),   # K* reset to 206 in collect(), 2026-11-20
    "PCBM": dict(key="pcbm", K_full=112, K_star=84, rank="dkn"),
}
import yaml  # noqa: E402
_CUBDEP = yaml.safe_load((EXP / "cub_pruned_head_protocols/config.yaml").read_text())["deployed"]
for _m, _d in CUB.items():
    _j = json.loads((RUNC / _d["key"] / "deployed.json").read_text())
    _d["dep"] = tuple(float(v) for v in _CUBDEP[_d["key"]])
    _d["dep_exact"] = (100 * _j["clean"], 100 * float(_j["corrupt_by_sev"]["3"]))
    assert max(abs(a - b) for a, b in zip(_d["dep"], _d["dep_exact"])) < 0.005, (_m, _d)

# Tuned strengths of the head-protocol table (App E tab:app:rq2:protocolsettings, rule (a) at K*), fixed over K.
IMN_L2_TAG = {"DCBM": {"full": "sa0.000193", "dk": "sa0.000193", "rand": "sa5.18e-05"},
              "LF-CBM": {"full": "sa0.00268", "dk": "sa0.00268", "rand": "sa0.00268"},
              "PCBM": {"full": "sa0.00268", "dk": "sa0.00268", "rand": "sa0.00268"}}
IMN_OWN_MULT = {"DCBM": "0.1", "LF-CBM": "0.3", "PCBM": "0.1"}
CUB_L2_C = {"DCBM": {"full": 0.1, "dk": 0.1, "rand": 1.0},
            "LF-CBM": {"full": 0.01, "dk": 0.1, "rand": 0.1},
            "PCBM": {"full": 0.01, "dk": 0.1, "rand": 0.1}}

# Target grids (K < K_full) per protocol family, for the "pending" count.
RETRAIN_GRID = {"DCBM": [50, 100, 200, 400, 800, 1200, 1600],
                "LF-CBM": [400, 800, 1200, 1600, 2000, 2400, 2800, 3200, 3600, 4000],
                "PCBM": [400, 800, 1200, 1600, 2000, 2400, 2800, 3200, 3600, 4000]}
CUB_GRID = {"DCBM": [128, 256, 384, 512, 640, 768, 896], "LF-CBM": [41, 82, 123, 164, 206, 247, 288],
            "PCBM": [14, 28, 42, 56, 70, 84, 98]}

PROTOS = {  # key: (label, penalty, fit on) as in the head-protocol table
    "zero": ("zero-out", "deployed head, no fit", ""),
    "l2_c1": ("L2 refit", "L2, C = 1", None),
    "l2_tuned": ("L2 refit", "L2, tuned C", None),
    "own_dep": ("own-penalty refit", "own, deployed lambda", "val. pool"),
    "own_tuned": ("own-penalty refit", "own, tuned lambda", "val. pool"),
    "retrain": ("retrain", "own, deployed lambda", "train"),
}
ORDER = {"ImageNet": ["zero", "l2_c1", "l2_tuned", "own_dep", "own_tuned", "retrain"],
         "CUB": ["zero", "l2_c1", "l2_tuned", "retrain"]}


# ----------------------------------------------------------------------------- helpers
def jsonl(f: Path):
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def mean_pct(vals):
    """vals = list of (clean, corr) fractions -> (clean %, corr %, n)."""
    if not vals:
        return None
    a = 100 * np.asarray(vals, dtype=float)
    return (float(a[:, 0].mean()), float(a[:, 1].mean()), len(vals))


def split_arm(arm):
    m = re.fullmatch(r"(dkn|dk|rand)(\d+)", arm)
    return (m.group(1), int(m.group(2))) if m else (arm, None)


def proto_rec(full, dk, rand, grid_note, notes=""):
    """full = (c, x, n); dk / rand = {K: (c, x, n)}."""
    return {"full": full, "dk": dk, "rand": rand, "grid_note": grid_note, "notes": notes}


def from_seed_rows(rows, rank="dk"):
    """rows = {(arm, seed): (clean, corr) fractions} -> full, dk{K}, rand{K} (seed means)."""
    by = {}
    for (arm, s), v in rows.items():
        by.setdefault(arm, []).append(v)
    full = mean_pct(by.get("full", []))
    dk, rand = {}, {}
    for arm, v in by.items():
        pre, K = split_arm(arm)
        if K is None:
            continue
        if pre == rank:
            dk[K] = mean_pct(v)
        elif pre == "rand":
            rand[K] = mean_pct(v)
    return full, dk, rand


# ----------------------------------------------------------------------------- ImageNet readers
def imn_zero(m):
    d = pd.read_csv(ZS / f"imagenet_{IMN[m]['key']}_zero_out_sweep.csv")
    Kf = IMN[m]["K_full"]
    dk = {int(r.K): (100 * r.clean, 100 * r.corrupt_sev3, 1) for r in d[d.arm == "dk"].itertuples()}
    rand = {int(K): mean_pct(g[["clean", "corrupt_sev3"]].values.tolist())
            for K, g in d[d.arm == "rand"].groupby("K")}
    full = dk.pop(Kf)
    rand.pop(Kf, None)
    return proto_rec(full, dk, rand, "step 10 (dk_zero_out_sweep)")


def imn_l2_c1(m):
    if m == "DCBM":
        d = pd.read_csv(EXP / "imagenet_concept_shift_robust_set/ablation_capacity_matched.csv")
        d = d.rename(columns={"K_wanted": "K", "corrupt": "x", "clean": "c"})
        dka, ra, col = "B_prune_dk_hold3", ["B_prune_rand0", "B_prune_rand1", "B_prune_rand2"], "arm"
    else:
        f = ("imagenet_lfcbm_genericity/ablation_capacity_matched.csv" if m == "LF-CBM"
             else "imagenet_pcbm_genericity/mmL_ablation_capacity_matched.csv")
        d = pd.read_csv(EXP / f).rename(columns={"clean_acc": "c", "corrupt_acc_sev3": "x"})
        dka, ra, col = "dk", ["rand0", "rand1", "rand2"], "rank"
    Kf = IMN[m]["K_full"]
    g = lambda arms, K: mean_pct(d[d[col].isin(arms) & (d.K == K)][["c", "x"]].values.tolist())  # noqa: E731
    ks = sorted(int(k) for k in d[d[col] == dka].K.unique())
    dk = {K: g([dka], K) for K in ks if K != Kf}
    rand = {K: g(ra, K) for K in ks if K != Kf and g(ra, K)}
    return proto_rec(g([dka], Kf), dk, rand, "submitted figure grid (ablation_capacity_matched.csv of the earlier version)",
                     "DCBM d_k = submitted dk_hold3 ranking" if m == "DCBM" else "")


def imn_l2_tuned(m):
    root = VP / "l2_sweep" / IMN[m]["l2key"]
    tag = IMN_L2_TAG[m]
    rows = {}
    for p in sorted(root.glob("*_seed*")):
        arm, s = p.name.rsplit("_seed", 1)
        pre, K = split_arm(arm)
        kind = "full" if arm == "full" else pre
        if kind not in tag or not (p / f"{tag[kind]}.json").exists():
            continue
        t = tag[kind]
        r = json.loads((p / f"{t}.json").read_text())
        rows[(arm, int(s))] = (r["clean"], r["corrupt_sev3"])
    full, dk, rand = from_seed_rows(rows)
    return proto_rec(full, dk, rand, "retrain grid (E20 + kdagger)",
                     f"C fixed at the K* choice: full / d_k {tag['dk']}, random {tag['rand']}")


def _dcbm_eval(roots):
    rows = {}
    for r in roots:
        for row in jsonl(r / "eval_results.jsonl"):
            rows[(row["arm"], row["seed"])] = (row["clean"], row["corrupt_mean"])
    return rows


def _family_runs(roots, key):
    rows = {}
    for r in roots:
        for f in sorted((r / "runs" / key).glob("*_seed*.json")):
            arm, s = f.stem.rsplit("_seed", 1)
            if (arm, int(s)) in rows:
                continue
            j = json.loads(f.read_text())
            rows[(arm, int(s))] = (j["clean"], j["corrupt_sev3"])
    return rows


def imn_own(m, tuned):
    key = IMN[m]["key"]
    if tuned:
        mult = IMN_OWN_MULT[m]
        roots = ([VP / f"dcbm_lam{mult}", VP / "k_sweep" / f"dcbm_lam{mult}"] if m == "DCBM"
                 else [VP / f"family_lam{mult}", VP / "k_sweep" / f"family_lam{mult}"])
    else:
        roots = [VP / ("dcbm" if m == "DCBM" else "family")]
    rows = _dcbm_eval(roots) if m == "DCBM" else _family_runs(roots, key)
    full, dk, rand = from_seed_rows(rows)
    note = f"strength x{IMN_OWN_MULT[m]} of deployed" if tuned else "deployed strength"
    return proto_rec(full, dk, rand, "retrain grid (E7 / E16 + kdagger)", note)


def imn_retrain(m):
    if m == "DCBM":
        rows = _dcbm_eval([EXP / "imagenet_pruned_bank_deployed_retrain"])
    else:
        rows = _family_runs([EXP / "imagenet_pruned_concepts_family_retrain"], IMN[m]["key"])
    full, dk, rand = from_seed_rows(rows)
    return proto_rec(full, dk, rand, "retrain grid", "LF-CBM / PCBM full set: seed 0 only" if m != "DCBM" else "")


# ----------------------------------------------------------------------------- CUB readers
def cub_zero(m):
    key, Kf = CUB[m]["key"], CUB[m]["K_full"]
    d = pd.read_csv(ZS / f"cub_{key}_zero_out_sweep.csv")
    rand = {int(K): mean_pct(g[["clean", "corrupt_sev3"]].values.tolist())
            for K, g in d[d.arm == "rand"].groupby("K") if K != Kf}
    dkrows = {int(r.K): (100 * r.clean, 100 * r.corrupt_sev3, 1) for r in d[d.arm == "dk"].itertuples()}
    full = dkrows.pop(Kf)
    if CUB[m]["rank"] == "dkn":                           # d~_k zero-out cells, 12.5 % grid
        dk = {}
        for f in sorted((CUBP / key / "zero").glob("dkn*_seed0.json")):
            j = json.loads(f.read_text())
            dk[int(j["K"])] = (100 * j["clean"], 100 * j["corrupt_sev3"], 1)
        return proto_rec(full, dk, rand, "12.5 % grid (d~_k zero-out cells)",
                         "d~_k cells from cub_pruned_head_protocols; the step-5 sweep is d_k-ranked (supplementary row)")
    if m == "LF-CBM":                                     # 2026-11-20: K*=206 is off the step-10 sweep; add the
        for f in sorted((CUBP / key / "zero").glob("*_seed*.json")):   # E18 zero-out cells (same d_k ranking and
            j = json.loads(f.read_text())                 # rand draws as the sweep, identical at 41/82/164/247)
            pre, K = split_arm(j["arm"])
            if K is None or K in dkrows or pre not in ("dk", "rand"):
                continue
            if pre == "dk":
                dkrows[K] = (100 * j["clean"], 100 * j["corrupt_sev3"], 1)
            else:
                rand.setdefault(K, []).append((j["clean"], j["corrupt_sev3"]))
        rand = {K: (mean_pct(v) if isinstance(v, list) else v) for K, v in rand.items()}
        return proto_rec(full, dkrows, rand, "step 10 (dk_zero_out_sweep) + E18 cell at K* = 206")
    return proto_rec(full, dkrows, rand, "step 10 (dk_zero_out_sweep)")


def cub_zero_pcbm_dk_fine():
    d = pd.read_csv(ZS / "cub_pcbm_zero_out_sweep.csv")
    dk = {int(r.K): (100 * r.clean, 100 * r.corrupt_sev3, 1) for r in d[d.arm == "dk"].itertuples()}
    rand = {int(K): mean_pct(g[["clean", "corrupt_sev3"]].values.tolist()) for K, g in d[d.arm == "rand"].groupby("K")}
    full = dk.pop(112)
    rand.pop(112, None)
    return proto_rec(full, dk, rand, "step 5 (dk_zero_out_sweep, d_k ranking)", "supplementary: d_k, not d~_k")


def cub_l2(m, tuned):
    key, rank = CUB[m]["key"], CUB[m]["rank"]
    Cs = CUB_L2_C[m] if tuned else {"full": 1.0, "dk": 1.0, "rand": 1.0}
    rows = {}
    for arm_kind, C in Cs.items():
        for f in sorted((CUBP / key / "l2" / f"C{C:g}").glob("*_seed*.json")):
            arm, s = f.stem.rsplit("_seed", 1)
            pre, K = split_arm(arm)
            kind = "full" if arm == "full" else ("dk" if pre == rank else pre)
            if kind != arm_kind:
                continue
            j = json.loads(f.read_text())
            rows[(arm, int(s))] = (j["clean"], j["corrupt_sev3"])
    full, dk, rand = from_seed_rows(rows, rank)
    return proto_rec(full, dk, rand, "12.5 % grid (E18 + kdagger)",
                     ("C fixed at the K* choice: full {full:g}, d_k {dk:g}, random {rand:g}".format(**Cs)) if tuned else "")


def cub_retrain(m):
    key, rank = CUB[m]["key"], CUB[m]["rank"]
    rows = {}
    for f in sorted((RUNC / key / "runs").glob("*_seed*.json")):
        arm, s = f.stem.rsplit("_seed", 1)
        pre, K = split_arm(arm)
        if arm != "full" and pre not in (rank, "rand"):
            continue
        j = json.loads(f.read_text())
        rows[(arm, int(s))] = (j["clean"], j["corrupt_sev3"])
    full, dk, rand = from_seed_rows(rows, rank)
    return proto_rec(full, dk, rand, "12.5 % grid (run C + kdagger)")


def collect():
    P = {"ImageNet": {}, "CUB": {}}
    for m in MODELS:
        P["ImageNet"][("zero", m)] = imn_zero(m)
        P["ImageNet"][("l2_c1", m)] = imn_l2_c1(m)
        P["ImageNet"][("l2_tuned", m)] = imn_l2_tuned(m)
        P["ImageNet"][("own_dep", m)] = imn_own(m, False)
        P["ImageNet"][("own_tuned", m)] = imn_own(m, True)
        P["ImageNet"][("retrain", m)] = imn_retrain(m)
        P["CUB"][("zero", m)] = cub_zero(m)
        P["CUB"][("l2_c1", m)] = cub_l2(m, False)
        P["CUB"][("l2_tuned", m)] = cub_l2(m, True)
        P["CUB"][("retrain", m)] = cub_retrain(m)
    # 2026-11-20: CUB LF-CBM K* = argmax of the retrain d_k corrupted (sev-3) accuracy over the full grid
    # (ks + ks_dense) -> 206 (was 164, the eighth-grid choice); it now has its dkd / LOCO / zero-out / L2
    # controls. "Gain at K*" of every CUB LF-CBM protocol row reads at this K; other models keep their K*.
    rec, Kf = P["CUB"][("retrain", "LF-CBM")], CUB["LF-CBM"]["K_full"]
    CUB["LF-CBM"]["K_star"] = max((K for K, v in rec["dk"].items() if v and K < Kf),
                                  key=lambda K: (rec["dk"][K][1], -K))
    print(f"CUB LF-CBM K* (retrain d_k corrupted argmax, full grid) = {CUB['LF-CBM']['K_star']}")
    return P


# ----------------------------------------------------------------------------- K-dagger
def kdagger(rec, dep, K_full, budget):
    """-> (K, clean delta, corr delta, flag) over the d_k grid K < K_full, or None if empty."""
    pts = sorted((K, v[0] - dep[0], v[1] - dep[1]) for K, v in rec["dk"].items() if v and K < K_full)
    if not pts:
        return None
    if budget is None:
        K, c, x = max(pts, key=lambda p: (p[2], -p[0]))
        return K, c, x, ""
    ok = [p for p in pts if p[1] >= -budget - 1e-9]
    if ok:
        K, c, x = max(ok, key=lambda p: (p[2], -p[0]))
        return K, c, x, ""
    K, c, x = max(pts, key=lambda p: (p[1], -p[0]))
    return K, c, x, "no K within budget (smallest clean loss)"


def grid_summary(rec, K_full, target):
    ks = sorted(K for K, v in rec["dk"].items() if v and K < K_full)
    pend = [K for K in (target or []) if K not in ks]
    if len(ks) > 20:
        steps = np.diff(ks)
        g = f"{ks[0]}-{ks[-1]}, step {int(np.median(steps))} ({len(ks)} sizes)"
    else:
        g = "{" + ", ".join(map(str, ks)) + "}"
    return ks, g, pend


# ----------------------------------------------------------------------------- the head-protocol table parse
def parse_table52():
    s = TEX.read_text()
    i = s.index(r"\label{tab:rq2:protocolgate}")
    body = s[i:s.index(r"\end{tabular}", i)]
    rows, ds = [], None
    for line in body.splitlines():
        if "&" not in line or "Dataset" in line or r"\multicolumn{3}" in line:
            continue
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        if cells[0] in ("ImageNet", "CUB"):
            ds = cells[0]
        pairs = re.findall(r"\$([+-]?[\d.]+)\$\s*/\s*\$([+-]?[\d.]+)\$", line)
        rows.append((ds, [(float(a), float(b)) for a, b in pairs]))
    out = {}
    for d in ("ImageNet", "CUB"):
        rr = [r for dd, r in rows if dd == d]
        keys = ["zero", "l2_c1", "l2_tuned", "own_dep", "own_tuned", "retrain"] if d == "ImageNet" \
            else ["zero", "l2_c1", "l2_tuned", "own", "retrain"]
        for k, pairs in zip(keys, rr):
            if len(pairs) == 6:
                out[(d, k)] = {"gate": pairs[:3], "gain": pairs[3:]}
    return out


def r1(x):
    """Round half away from zero to one decimal (the table's printing)."""
    return float(np.sign(x) * np.floor(abs(x) * 10 + 0.5) / 10)


def reproduction_check(P):
    if TEX is None or not TEX.exists():
        return 0, 0, []
    T = parse_table52()
    lines, n, nok = [], 0, 0
    for (d, k), tv in T.items():
        for mi, m in enumerate(MODELS):
            meta = IMN[m] if d == "ImageNet" else CUB[m]
            rec = P[d][(k, m)]
            dep = meta["dep"]
            g = (rec["full"][0] - dep[0], rec["full"][1] - dep[1]) if rec["full"] else (np.nan, np.nan)
            v = rec["dk"].get(meta["K_star"])
            a = (v[0] - dep[0], v[1] - dep[1]) if v else (np.nan, np.nan)
            for what, mine, tab in (("gate", g, tv["gate"][mi]), ("gain@K*", a, tv["gain"][mi])):
                for split, x, t in (("clean", mine[0], tab[0]), ("corr", mine[1], tab[1])):
                    n += 1
                    ok = np.isfinite(x) and abs(r1(x) - t) < 1e-6
                    near = np.isfinite(x) and abs(x - t) <= 0.1 + 1e-9
                    nok += ok
                    if not ok:
                        lines.append(f"  {d:8s} {k:9s} {m:6s} {what:7s} {split:5s} mine {x:+.3f} -> {r1(x):+.1f}  "
                                     f"table {t:+.1f}  {'within 0.1 pp' if near else 'MISMATCH'}")
    return n, nok, lines


# ----------------------------------------------------------------------------- build
def fmt(x, sign=True, d=2):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def build(P):
    rows = []
    for ds in ("ImageNet", "CUB"):
        for k in ORDER[ds]:
            lab, pen, fit = PROTOS[k]
            fit = fit if fit is not None else ("val. pool" if ds == "ImageNet" else "train")
            if k == "own_dep" and ds == "CUB":
                continue
            for m in MODELS:
                meta = IMN[m] if ds == "ImageNet" else CUB[m]
                rec = P[ds][(k, m)]
                dep, Kf = meta["dep"], meta["K_full"]
                target = None
                if k in ("l2_tuned", "own_dep", "own_tuned", "retrain") and ds == "ImageNet":
                    target = RETRAIN_GRID[m]
                elif ds == "CUB" and not (k == "zero" and m != "PCBM"):
                    target = CUB_GRID[m]
                ks, gnote, pend = grid_summary(rec, Kf, target)
                row = {"dataset": ds, "protocol": lab, "protocol_key": k, "penalty": pen, "fit_on": fit, "model": m,
                       "ranking": "d~_k (dkn)" if ds == "CUB" and m == "PCBM" else (
                           "d_k hold-3 (submitted)" if (ds, k, m) == ("ImageNet", "l2_c1", "DCBM") else "d_k"),
                       "K_full": Kf, "K_star": meta["K_star"], "deployed_clean": dep[0], "deployed_corr": dep[1],
                       "deployed_exact_clean": meta.get("dep_exact", dep)[0], "deployed_exact_corr": meta.get("dep_exact", dep)[1],
                       "full_clean": rec["full"][0] if rec["full"] else np.nan,
                       "full_corr": rec["full"][1] if rec["full"] else np.nan,
                       "full_n": rec["full"][2] if rec["full"] else 0,
                       "gate_clean": rec["full"][0] - dep[0] if rec["full"] else np.nan,
                       "gate_corr": rec["full"][1] - dep[1] if rec["full"] else np.nan,
                       "grid": " ".join(map(str, ks)), "grid_resolution": gnote, "grid_source": rec["grid_note"],
                       "n_grid": len(ks), "pending_K": " ".join(map(str, pend)), "notes": rec["notes"]}
                v = rec["dk"].get(meta["K_star"])
                row["gain_Kstar_clean"] = v[0] - dep[0] if v else np.nan
                row["gain_Kstar_corr"] = v[1] - dep[1] if v else np.nan
                for tag, b in (("kdag05", 0.5), ("kdag10", 1.0), ("kmax", None)):
                    r = kdagger(rec, dep, Kf, b)
                    if r is None:
                        row.update({tag: np.nan, f"{tag}_frac": np.nan, f"{tag}_clean": np.nan, f"{tag}_corr": np.nan,
                                    f"{tag}_flag": "no cells", f"{tag}_n": 0, f"{tag}_rand_clean": np.nan,
                                    f"{tag}_rand_corr": np.nan, f"{tag}_minus_full_corr": np.nan})
                        continue
                    K, c, x, flag = r
                    rv = rec["rand"].get(K)
                    row.update({tag: K, f"{tag}_frac": K / Kf, f"{tag}_clean": c, f"{tag}_corr": x, f"{tag}_flag": flag,
                                f"{tag}_n": rec["dk"][K][2],
                                f"{tag}_rand_clean": rv[0] - dep[0] if rv else np.nan,
                                f"{tag}_rand_corr": rv[1] - dep[1] if rv else np.nan,
                                f"{tag}_minus_full_corr": rec["dk"][K][1] - rec["full"][1] if rec["full"] else np.nan})
                rows.append(row)
    df = pd.DataFrame(rows)
    sup = cub_zero_pcbm_dk_fine()
    dep = CUB["PCBM"]["dep"]
    srow = dict(df[(df.dataset == "CUB") & (df.protocol_key == "zero") & (df.model == "PCBM")].iloc[0])
    ks, gnote, _ = grid_summary(sup, 112, None)
    srow.update(protocol="zero-out (supplementary, d_k step 5)", protocol_key="zero_dk_fine", ranking="d_k",
                grid=" ".join(map(str, ks)), grid_resolution=gnote, grid_source=sup["grid_note"], n_grid=len(ks),
                pending_K="", notes=sup["notes"])
    v = sup["dk"].get(84)
    srow.update(gain_Kstar_clean=v[0] - dep[0], gain_Kstar_corr=v[1] - dep[1])
    for tag, b in (("kdag05", 0.5), ("kdag10", 1.0), ("kmax", None)):
        K, c, x, flag = kdagger(sup, dep, 112, b)
        rv = sup["rand"].get(K)
        srow.update({tag: K, f"{tag}_frac": K / 112, f"{tag}_clean": c, f"{tag}_corr": x, f"{tag}_flag": flag,
                     f"{tag}_n": 1, f"{tag}_rand_clean": rv[0] - dep[0] if rv else np.nan,
                     f"{tag}_rand_corr": rv[1] - dep[1] if rv else np.nan,
                     f"{tag}_minus_full_corr": sup["dk"][K][1] - sup["full"][1]})
    df = pd.concat([df, pd.DataFrame([srow])], ignore_index=True)
    return df


def write_md(df, check):
    n, nok, bad = check
    L = ["# Per-protocol best size K† for the head protocols of the head-protocol table", "",
         "Generated by `build_table.py` (do not edit by hand). Top-1 %, deltas in pp against the deployed head, "
         "clean / corrupted (severity-3 mean over ten corruptions). Gate = full-set head − deployed (unchanged from "
         "the head-protocol table). K† = argmax over the protocol's own grid (K < K_full) of the corrupted gain subject to clean ≥ "
         "deployed − 0.5 pp; `*` = no K within budget, K with the smallest clean loss shown. Random = mean of three "
         "draws at K† (– = no random cell at that K). K†′ (1.0 pp) and the unconstrained argmax are in the CSV.", "",
         f"Reproduction of the head-protocol table (gate and gain at K*, one decimal): {nok} / {n} cells identical"
         + ("." if not bad else "; differences below."), ""]
    if bad:
        L += ["```"] + bad + ["```", ""]
    L += ["| dataset | protocol | penalty | fit on | model | gate clean / corr | gain at K* (K*) | K† (K/K_full) | Δ at K† clean / corr | random at K† | d_k − full at K† (corr) | grid | pending K |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        kd = "–" if not np.isfinite(r.kdag05) else f"{int(r.kdag05)} ({r.kdag05_frac:.2f}){' *' if r.kdag05_flag else ''}"
        L.append(f"| {r.dataset} | {r.protocol} | {r.penalty} | {r.fit_on} | {r.model} | "
                 f"{fmt(r.gate_clean)} / {fmt(r.gate_corr)} | {fmt(r.gain_Kstar_clean)} / {fmt(r.gain_Kstar_corr)} ({r.K_star}) | "
                 f"{kd} | {fmt(r.kdag05_clean)} / {fmt(r.kdag05_corr)} | {fmt(r.kdag05_rand_clean)} / {fmt(r.kdag05_rand_corr)} | "
                 f"{fmt(r.kdag05_minus_full_corr)} | {r.grid_resolution} | {r.pending_K or '–'} |")
    L += ["", "Notes per row (CSV column `notes`):", ""]
    for r in df.itertuples():
        if r.notes:
            L.append(f"- {r.dataset} {r.protocol} ({r.penalty}) {r.model}: {r.notes}")
    (OUT / "kdagger_table.md").write_text("\n".join(L) + "\n")
    return "\n".join(L)


def tex_pair(a, b):
    f = lambda x: "--" if not np.isfinite(x) else ("$0.0$" if r1(x) == 0 else f"${r1(x):+.1f}$")  # noqa: E731
    return f"{f(a)} / {f(b)}"


def write_tex(df):
    L = ["% Generated by experiments/protocol_kdagger_table/build_table.py (candidate for tab:rq2:protocolgate; author review).",
         "% Gate as in the head-protocol table; gain = d_k - deployed at K-dagger (clean >= deployed - 0.5 pp, argmax corrupted), K-dagger as K (K/K_full).",
         "% $^{\\ast}$ = no K of the grid within the clean budget, the K with the smallest clean loss is shown.",
         r"\begin{tabular}{llllrrrrrrrrr}", r"\toprule",
         r"& & & & \multicolumn{3}{c}{full$-$deployed, nearer $0$ better} & \multicolumn{3}{c}{$K^\dagger$ ($K/K_{\mathrm{full}}$)} & \multicolumn{3}{c}{pruning gain at $K^\dagger$, $d_k-$deployed $\uparrow$} \\",
         r"& & & & \multicolumn{3}{c}{clean / corr.\ (pp)} & & & & \multicolumn{3}{c}{clean / corr.\ (pp)} \\",
         r"\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
         r"Dataset & Protocol & Penalty & Fit on & DCBM & LF-CBM & PCBM & DCBM & LF-CBM & PCBM & DCBM & LF-CBM & PCBM \\",
         r"\midrule"]
    pen_tex = {"L2, C = 1": r"$L_2$, $C = 1$", "L2, tuned C": r"$L_2$, tuned $C$",
               "own, deployed lambda": r"own, deployed $\lambda$", "own, tuned lambda": r"own, tuned $\lambda$"}
    prot_tex = {"L2 refit": r"$L_2$ refit"}
    main = df[df.protocol_key != "zero_dk_fine"]
    for ds in ("ImageNet", "CUB"):
        first = True
        for k in ORDER[ds] + (["own_dep_cub"] if ds == "CUB" else []):
            if k == "own_dep_cub":
                L.insert(len(L) - 1, r"         & own-penalty refit & own                      & val.\ pool & -- & -- & -- & -- & -- & -- & -- & -- & -- \\")
                continue
            g = main[(main.dataset == ds) & (main.protocol_key == k)].set_index("model")
            r0 = g.iloc[0]
            lead = ds if first else ""
            first = False
            if k == "zero":
                mid = r"zero-out & \multicolumn{2}{l}{deployed head, no fit}"
            else:
                fit = r"val.\ pool" if r0.fit_on == "val. pool" else "train"
                mid = f"{prot_tex.get(r0.protocol, r0.protocol)} & {pen_tex.get(r0.penalty, r0.penalty)} & {fit}"
            gate = " & ".join(tex_pair(g.loc[m, "gate_clean"], g.loc[m, "gate_corr"]) for m in MODELS)
            kd = " & ".join("--" if not np.isfinite(g.loc[m, "kdag05"]) else
                            f"${int(g.loc[m, 'kdag05'])}$ (${g.loc[m, 'kdag05_frac']:.2f}$)"
                            + (r"$^{\ast}$" if g.loc[m, "kdag05_flag"] else "") for m in MODELS)
            gain = " & ".join(tex_pair(g.loc[m, "kdag05_clean"], g.loc[m, "kdag05_corr"]) for m in MODELS)
            L.append(f"{lead} & {mid} & {gate} & {kd} & {gain} \\\\")
        if ds == "ImageNet":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    # CUB own-penalty placeholder sits after the L2 rows as in the head-protocol table
    (OUT / "tab_rq2_protocolgate_kdagger.tex").write_text("\n".join(L) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    P = collect()
    check = reproduction_check(P)
    n, nok, bad = check
    if n:
        print(f"Reproduction check vs the head-protocol table (parsed from {TEX}): {nok} / {n} cells identical at one decimal")
    for b in bad:
        print(b)
    df = build(P)
    df.to_csv(OUT / "kdagger_table.csv", index=False, float_format="%.4f")
    print(write_md(df, check))
    write_tex(df)
    print(f"\nwrote {OUT / 'kdagger_table.csv'}, {OUT / 'kdagger_table.md'}, {OUT / 'tab_rq2_protocolgate_kdagger.tex'}")


if __name__ == "__main__":
    main()

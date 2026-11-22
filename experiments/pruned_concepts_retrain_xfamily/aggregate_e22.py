#!/usr/bin/env python
"""E22 tables: pruned-head F / L_E vs the deployed model.
Version 1 (2026-11-07): CUB, per severity. Reads results/cub/<fam>/explanation_detail_{K,randK}<K>_seed0.json and
concept_topk_stability/cub/<fam>_explanation_detail.json; prints a markdown table.
Version 2 (2026-11-08, J3): + CUB smallest plateau K (LF-CBM 82, SALF-CBM 92) and the compact tab:rq2:prunedexpl
layout (sev-3, deployed / d_k / random, clean top-k overlap with the deployed explanation) for the reported K and
the smallest plateau K; + ImageNet at the reported K, one block per top-k in {1, 3, 5}, deployed reference from
results/imagenet/<fam>/explanation_detail_deployed_top<k>.json.
Follow-up (2026-11-08): --imagenet-k {reported,argmax}; argmax = K* of the argmax-corrupted rule (DCBM 1200, LF-CBM 3600).
J5 (2026-11-10): --imagenet-k kmin = K_min, smallest plateau size (DCBM 800, LF-CBM 1600, PCBM 3200, SALF-CBM 2048).
F = flip_rate, L_E = 1 - shown_jaccard, both means over the ten corruptions at that severity."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEP = HERE.parents[0] / "concept_topk_stability" / "cub"
NAME = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "salfcbm": "SALF-CBM"}
MODELS = [("dcbm", 256), ("dcbm", 128), ("lfcbm", 164), ("lfcbm", 247), ("lfcbm", 82), ("pcbm", 84),
          ("salfcbm", 277), ("salfcbm", 92)]
CUB_REPORTED = [("dcbm", 256), ("lfcbm", 247), ("pcbm", 84), ("salfcbm", 277)]       # tab:rq2:prunedexpl
CUB_SMALLEST = [("dcbm", 128), ("lfcbm", 82), ("pcbm", 84), ("salfcbm", 92)]         # smallest plateau K (J3)
IMN_K = {"reported": [("dcbm", 1600), ("lfcbm", 4000), ("pcbm", 4000), ("salfcbm", 3600)],  # tab:rq2:plateau_imn (J3)
         "argmax": [("dcbm", 1200), ("lfcbm", 3600), ("pcbm", 4000), ("salfcbm", 3600)],    # K* = argmax corrupted acc (2026-11-08)
         "kmin": [("dcbm", 800), ("lfcbm", 1600), ("pcbm", 3200), ("salfcbm", 2048)]}      # K_min = smallest plateau size (J5)
RES = HERE / "results"
SEVS = (1, 3, 5)


def fmt(v):
    return f"{100 * v:.1f}"


def _load(p):
    return json.loads(p.read_text()) if p.exists() else None


def compact(title, rows_in, ds, k, dep_path):
    """tab:rq2:prunedexpl layout: sev-3 F and L_E deployed / d_k / random (%), clean overlap = dep_share."""
    out = [f"**{title}**", "",
           "| model | K | n_pop dep / d_k / rand | F dep. | F d_k | F rand | L_E dep. | L_E d_k | L_E rand "
           "| overlap d_k (share / renorm / J restr.) | overlap rand (share) |", "|" + "---|" * 11]
    suf = "" if ds == "cub" else f"_top{k}"
    for fam, K in rows_in:
        dep = _load(dep_path(fam, k))
        dk = _load(RES / ds / fam / f"explanation_detail_K{K}_seed0{suf}.json")
        rd = _load(RES / ds / fam / f"explanation_detail_randK{K}_seed0{suf}.json")
        if not (dep and dk and rd):
            out.append(f"| {NAME[fam]} | {K} | missing (dep {bool(dep)}, d_k {bool(dk)}, rand {bool(rd)}) |")
            continue
        for d in (dep, dk, rd):
            assert len(d["cells"]) == 50 and int(d["topk"]) == k, (fam, K, k)
        F = [fmt(d["per_severity"]["sev3"]["flip_rate"]) for d in (dep, dk, rd)]
        L = [fmt(1 - d["per_severity"]["sev3"]["shown_jaccard"]) for d in (dep, dk, rd)]
        c, cr = dk["clean"], rd["clean"]
        out.append(f"| {NAME[fam]} | {K} | {dep['n_pop']} / {dk['n_pop']} / {rd['n_pop']} | " + " | ".join(F + L)
                   + f" | {fmt(c['dep_share'])} / {fmt(c['dep_share_renorm'])} / {fmt(c['dep_jaccard_restricted'])}"
                   f" | {fmt(cr['dep_share'])} |")
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagenet-k", nargs="*", default=["reported", "argmax"], choices=sorted(IMN_K),
                    help="which ImageNet K set(s) to print (reported = 1600/4000/4000/3600, argmax = 1200/3600/4000/3600, kmin = 800/1600/3200/2048)")
    a = ap.parse_args()
    full_table()
    cub_dep = lambda fam, k: DEP / f"{fam}_explanation_detail.json"
    imn_dep = lambda fam, k: RES / "imagenet" / fam / f"explanation_detail_deployed_top{k}.json"
    blocks = [compact("CUB, reported K (tab:rq2:prunedexpl), top-5", CUB_REPORTED, "cub", 5, cub_dep), [""],
              compact("CUB, smallest plateau K, top-5", CUB_SMALLEST, "cub", 5, cub_dep)]
    for which in a.imagenet_k:
        for k in (1, 3, 5):
            blocks += [[""], compact(f"ImageNet, {which} K, top-{k}", IMN_K[which], "imagenet", k, imn_dep)]
    print()
    print("\n".join(line for b in blocks for line in b))


def full_table():
    hdr = ("| model | K | subset | n_pop | " + " | ".join(f"F s{s}" for s in SEVS) + " | "
           + " | ".join(f"L_E s{s}" for s in SEVS) + " | dep. F s1/s3/s5 | dep. L_E s1/s3/s5 | "
           "dep. overlap clean (share / renorm / J restr.) | dep. overlap shown s3 (share / renorm) |")
    rows = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for fam, K in MODELS:
        dep = json.loads((DEP / f"{fam}_explanation_detail.json").read_text())
        dps = dep["per_severity"]
        dF = "/".join(fmt(dps[f"sev{s}"]["flip_rate"]) for s in SEVS)
        dL = "/".join(fmt(1 - dps[f"sev{s}"]["shown_jaccard"]) for s in SEVS)
        for tag, sub in ((f"K{K}", "d_k"), (f"randK{K}", "rand")):
            p = HERE / "results" / "cub" / fam / f"explanation_detail_{tag}_seed0.json"
            if not p.exists():
                rows.append(f"| {NAME[fam]} | {K} | {sub} | missing |")
                continue
            d = json.loads(p.read_text())
            assert len(d["cells"]) == 50, (p, len(d["cells"]))
            ps, cl = d["per_severity"], d["clean"]
            rows.append(
                f"| {NAME[fam]} | {K} | {sub} | {d['n_pop']} | "
                + " | ".join(fmt(ps[f"sev{s}"]["flip_rate"]) for s in SEVS) + " | "
                + " | ".join(fmt(1 - ps[f"sev{s}"]["shown_jaccard"]) for s in SEVS) + f" | {dF} | {dL} | "
                f"{fmt(cl['dep_share'])} / {fmt(cl['dep_share_renorm'])} / {fmt(cl['dep_jaccard_restricted'])} | "
                f"{fmt(ps['sev3']['dep_share'])} / {fmt(ps['sev3']['dep_share_renorm'])} |")
    print("\n".join(rows))


if __name__ == "__main__":
    main()

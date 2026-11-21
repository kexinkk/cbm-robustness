#!/usr/bin/env python
"""Aggregate per-image scores of score.py into summary.{json,md} (E10, LOCO at K_best).

Per family, arms at K_best: deployed, retrained full, dk (all-cell ranking, leaky),
dkd (disjoint pool, all corruptions), LOCO (disjoint pool without the held-out
corruption), rand. For corruption c the LOCO row uses head loco_<c>_<K>; every other
row uses its single head on c. Per-image correctness is first averaged over seeds
(values in {0,1/3,2/3,1}; deployed = one head), then a paired bootstrap over the 50k
test images (1,000 draws, seed 0) gives 95% CIs for LOCO - X. The CI covers image
sampling only; seed spread is reported separately (std of the 3 per-seed means).

  acc_s3   mean over the 10 corruptions of sev-3 accuracy on the held-out corruption
  acc_all  mean over the 10 corruptions x 5 severities (all-severity view)
  loss_s3  clean - acc_s3 (clean of the same head; LOCO: clean of loco_<c> per c)

Re-running rewrites the tables and keeps any hand-written '## Reading' section of
summary.md. Version 1, 2026-10-30.
Version 2, 2026-11-08 (J1): --k fam=K [...] --tag T aggregates only those families at the given K
into summary_<T>.{json,md} (summary.md / summary.json untouched; the dated section in summary.md
is appended by hand from summary_<T>.md). Also writes the tab:rq2:loco view (deployed / dk /
LOCO / dkd sev-3 top-1 as fractions) at the end of the markdown.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from datasets.paths import DATA_DIR

HERE = Path(__file__).resolve().parent
PI = DATA_DIR / "imagenet_loco_bestk" / "per_image"
CORR = ["fog", "gaussian_noise", "motion_blur", "patch_masking", "salt_and_pepper",
        "jpeg_compression", "row_column_dropout", "random_pixel_dropout",
        "sparse_random_occlusion", "structured_pixel_dropout"]
SEVS = [1, 2, 3, 4, 5]
KBEST = {"dcbm": 1200, "lfcbm": 3600, "pcbm_mmL": 4000}
NAME = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm_mmL": "PCBM-mmL"}
N_TEST, N_BOOT, BOOT_SEED = 50_000, 1000, 0
ROWS = ["deployed", "full", "dk", "dkd", "loco", "rand"]
COMP = ["deployed", "full", "rand", "dk", "dkd"]


def load(fam: str, arm: str, seed: int) -> dict | None:
    p = PI / fam / f"{arm}_seed{seed}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return {k: np.unpackbits(z[k])[:N_TEST].astype(np.float32) for k in z.files}


def arm_name(row: str, K: int, c: str | None = None) -> str:
    return {"deployed": "deployed", "full": "full", "loco": f"loco_{c}_{K}"}.get(row, f"{row}{K}")


def seeds_of(row: str, fam: str) -> list[int]:
    if row == "deployed" or (row == "full" and fam != "dcbm"):
        return [0]
    return [0, 1, 2]


def cell_vecs(fam: str, row: str, K: int):
    """-> per corruption c: {'clean','s1'..'s5'} seed-averaged per-image vectors, plus per-seed accs."""
    out, per_seed = {}, {}
    cache = {}
    for c in CORR:
        arm = arm_name(row, K, c)
        recs = []
        for s in seeds_of(row, fam):
            if (arm, s) not in cache:
                cache[(arm, s)] = load(fam, arm, s)
            if cache[(arm, s)] is not None:
                recs.append((s, cache[(arm, s)]))
        if not recs:
            return None, None, 0
        if len(recs) < len(seeds_of(row, fam)):
            print(f"  [{fam}/{row}/{c}] only {len(recs)} seeds")
        keys = ["clean"] + [f"{c}_s{s}" for s in SEVS]
        out[c] = {k: np.mean([r[k] for _, r in recs], axis=0) for k in keys}
        per_seed[c] = {s: {k: float(r[k].mean()) for k in keys} for s, r in recs}
    return out, per_seed, min(len(v) for v in per_seed.values())


def stats(v: dict) -> dict[str, np.ndarray]:
    """Per-image vectors of the headline statistics (mean over the 10 corruptions)."""
    clean = np.mean([v[c]["clean"] for c in CORR], axis=0)
    s3 = np.mean([v[c][f"{c}_s3"] for c in CORR], axis=0)
    allsev = np.mean([v[c][f"{c}_s{s}"] for c in CORR for s in SEVS], axis=0)
    loss = np.mean([v[c]["clean"] - v[c][f"{c}_s3"] for c in CORR], axis=0)
    return {"clean": clean, "acc_s3": s3, "acc_all": allsev, "loss_s3": loss}


def boot(d: np.ndarray, idx: np.ndarray) -> dict:
    m = d[idx].mean(1)
    return {"delta": float(d.mean()), "lo": float(np.percentile(m, 2.5)),
            "hi": float(np.percentile(m, 97.5))}


def fmt_ci(r: dict, scale=100) -> str:
    return f"{scale * r['delta']:+.1f} [{scale * r['lo']:+.1f}, {scale * r['hi']:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", nargs="+", default=[], metavar="FAM=K")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    global KBEST
    if a.k:
        KBEST = {f: int(K) for f, K in (kv.split("=") for kv in a.k)}
        assert a.tag, "--tag is required with --k (keeps summary.md untouched)"
    idx = np.random.default_rng(BOOT_SEED).integers(0, N_TEST, size=(N_BOOT, N_TEST))
    summary, md = {"protocol": __doc__.split("\n\n")[1].replace("\n", " "),
                   "k_best": KBEST, "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                   "families": {}}, []
    for fam, K in KBEST.items():
        vecs, seedacc, nseed = {}, {}, {}
        for r in ROWS:
            v, ps, ns = cell_vecs(fam, r, K)
            if v is not None:
                vecs[r], seedacc[r], nseed[r] = v, ps, ns
        if "loco" not in vecs or "deployed" not in vecs:
            print(f"[{fam}] LOCO or deployed scores missing — skipped")
            continue
        st = {r: stats(v) for r, v in vecs.items()}
        fs = {"K": K, "rows": {}, "per_corruption": {}}
        for r in vecs:
            row = {k: float(x.mean()) for k, x in st[r].items()}
            row["n_seeds"] = nseed[r]
            if r != "deployed":
                ps = [np.mean([seedacc[r][c][s][f"{c}_s3"] for c in CORR])
                      for s in seedacc[r][CORR[0]]]
                row["acc_s3_seed_std"] = float(np.std(ps, ddof=1)) if len(ps) > 1 else None
            if r != "loco":
                row["vs_loco"] = {k: boot(st["loco"][k] - st[r][k], idx)
                                  for k in ("clean", "acc_s3", "acc_all", "loss_s3")}
            fs["rows"][r] = row
        for c in CORR:
            pc = {r: float(vecs[r][c][f"{c}_s3"].mean()) for r in vecs}
            for r in ("deployed", "rand", "dkd", "dk"):
                if r in vecs:
                    pc[f"loco_minus_{r}"] = boot(vecs["loco"][c][f"{c}_s3"] - vecs[r][c][f"{c}_s3"], idx)
            fs["per_corruption"][c] = pc
        fs["n_loco_gt_deployed_s3"] = int(sum(fs["per_corruption"][c]["loco"] >
                                               fs["per_corruption"][c]["deployed"] for c in CORR))
        if "rand" in vecs:
            fs["n_loco_gt_rand_s3"] = int(sum(fs["per_corruption"][c]["loco"] >
                                               fs["per_corruption"][c]["rand"] for c in CORR))
        summary["families"][fam] = fs

        # ---- markdown
        md += [f"### {NAME[fam]} (K = {K})", "",
               "| row | seeds | clean | acc held-out s3 | loss s3 | acc held-out all-sev | "
               "LOCO − row: acc s3 [95% CI] | LOCO − row: loss s3 | LOCO − row: all-sev |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in ROWS:
            if r not in fs["rows"]:
                md.append(f"| {r} | — | not scored | | | | | | |"); continue
            x = fs["rows"][r]
            sd = f" ±{100 * x['acc_s3_seed_std']:.1f}" if x.get("acc_s3_seed_std") else ""
            d = x.get("vs_loco")
            dd = ("—", "—", "—") if d is None else (fmt_ci(d["acc_s3"]), fmt_ci(d["loss_s3"]),
                                                     fmt_ci(d["acc_all"]))
            md.append(f"| {r} | {x['n_seeds']} | {100 * x['clean']:.1f} | {100 * x['acc_s3']:.1f}{sd} | "
                      f"{100 * x['loss_s3']:.1f} | {100 * x['acc_all']:.1f} | {dd[0]} | {dd[1]} | {dd[2]} |")
        md += ["", f"LOCO > deployed on {fs['n_loco_gt_deployed_s3']}/10 corruptions (sev 3)"
               + (f"; LOCO > rand on {fs['n_loco_gt_rand_s3']}/10." if "n_loco_gt_rand_s3" in fs else "."),
               "", "<details><summary>per corruption, sev 3 (pp)</summary>", "",
               "| corruption | deployed | full | dk | dkd | rand | LOCO | LOCO − deployed | LOCO − rand | LOCO − dkd |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for c in CORR:
            p = fs["per_corruption"][c]
            g = lambda r: f"{100 * p[r]:.1f}" if r in p else "—"
            h = lambda r: fmt_ci(p[f"loco_minus_{r}"]) if f"loco_minus_{r}" in p else "—"
            md.append(f"| {c} | {g('deployed')} | {g('full')} | {g('dk')} | {g('dkd')} | {g('rand')} | "
                      f"{g('loco')} | {h('deployed')} | {h('rand')} | {h('dkd')} |")
        md += ["", "</details>", ""]

    md += ["#### tab:rq2:loco view (sev-3 top-1 on the held-out corruption, mean over 10 types)", "",
           "| model | K | deployed | test-cell d_k | LOCO d_k | disjoint d_k |", "|---|---|---|---|---|---|"]
    for fam, fs in summary["families"].items():
        g = lambda r: f"{fs['rows'][r]['acc_s3']:.3f}" if r in fs["rows"] else "—"
        md.append(f"| {NAME[fam]} | {fs['K']} | {g('deployed')} | {g('dk')} | {g('loco')} | {g('dkd')} |")
    md.append("")
    if a.tag:
        (HERE / f"summary_{a.tag}.json").write_text(json.dumps(summary, indent=1))
        (HERE / f"summary_{a.tag}.md").write_text("\n".join(md) + "\n")
        print("\n".join(md))
        return
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1))
    old = (HERE / "summary.md").read_text() if (HERE / "summary.md").exists() else ""
    m = re.search(r"^## Reading.*", old, flags=re.S | re.M)
    reading = m.group(0) if m else "## Reading\n\n(pending)\n"
    head = ["# E10 — ImageNet LOCO at the best-accuracy K", "",
            "Generated by `aggregate.py` from per-image scores (`score.py`). Accuracies in %, Δ in pp. "
            "Held-out = the corruption excluded from the LOCO ranking; non-LOCO rows are scored on the same "
            "corruption. Seed-averaged per-image correctness; paired bootstrap over 50k test images "
            f"({N_BOOT} draws). ± = std of the 3 per-seed sev-3 means.", "", "## Tables", ""]
    (HERE / "summary.md").write_text("\n".join(head + md) + "\n" + reading)
    print("\n".join(md))


if __name__ == "__main__":
    main()

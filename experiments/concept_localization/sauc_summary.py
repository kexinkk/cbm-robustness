#!/usr/bin/env python
"""E14 driver + summary (added 2026-10-30). CPU.

1. For every <ds>/<set>/localization.json with saved maps and an object gt.pt (CUB, ImageNet; SkinCon /
   Derm7pt only if their gt.pt exists at run time): compute_metrics.add_sauc (merge the shuffled-AUC keys;
   skip-if-exists per (ds, set)), parallel over map sets (fork pool, negatives prepared once per dataset).
2. sauc_summary.{json,md}: per dataset rows = the deployed families + image-free bars (prior, centre sigma 56,
   uniform, random-direction LeGrad), columns = clean object sAUC (class map, concept mean), part sAUC (CUB),
   sev 3 / 5 values (mean over the 10 corruptions) and the share of the above-chance margin kept,
   (sev - 0.5) / (clean - 0.5); Kendall tau of the family ranking under sAUC vs IoU / locality.

    python experiments/concept_localization/sauc_summary.py [--procs 16] [--summary-only]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import traceback
from pathlib import Path

import torch
from scipy.stats import kendalltau

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compute_metrics as CM  # noqa: E402

FAMS = {"cub": ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"], "imagenet": ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm"],
        "skincon": ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"], "derm7pt": ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"]}
NAMES = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "cfm": "CFM", "salfcbm": "SALF-CBM", "slcbm": "SL-CBM",
         "legrad_random": "random-direction LeGrad"}


def _work(task):
    ds, fam = task
    torch.set_num_threads(1)
    try:
        return ds, fam, CM.add_sauc(ds, fam), None
    except Exception:  # noqa: BLE001
        return ds, fam, False, traceback.format_exc()


def kept(sev, clean):
    return None if sev is None or clean is None or abs(clean - 0.5) < 1e-9 else (sev - 0.5) / (clean - 0.5)


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def summarize() -> dict:
    out = {}
    md = ["# E14 shuffled AUC (sAUC) summary", "",
          "Object sAUC: positives = the image's GT mask pixels (CUB bird mask, ImageNet boxes), negatives = as many "
          "locations drawn from the other images' masks (seed 0); per-image AUC of the map, mean over images. Part sAUC "
          "(CUB): part-labelled concepts of the clean top-5 (v1 mapping), positives = the concept's keypoint-Voronoi part "
          "region, negatives = the same part in other images. sev 3 / 5 = mean over the 10 corruptions; kept = "
          "(sev - 0.5) / (clean - 0.5), the share of the above-0.5 margin retained. ±: 1.96 sd / sqrt(n) over images.", ""]
    for ds in ("cub", "imagenet", "skincon", "derm7pt"):
        rows = {}
        for fam in FAMS[ds] + ["legrad_random"]:
            jp = HERE / ds / fam / "localization.json"
            if not jp.exists():
                continue
            j = json.loads(jp.read_text())
            if "sauc_obj_class" not in j["clean"]:
                continue
            c, ps = j["clean"], j["per_severity_mean"]
            r = {k: c.get(k) for k in ("sauc_obj_class", "sauc_obj_class_ci95", "sauc_obj_concept", "sauc_obj_concept_ci95",
                                       "sauc_part", "n_sauc_part_pairs", "concept_iou", "class_iou", "concept_prec_iou",
                                       "class_prec_iou", "locality")}
            for sv in ("3", "5"):
                for k in ("sauc_obj_class", "sauc_obj_concept", "sauc_part"):
                    v = ps.get(sv, {}).get(k)
                    r[f"{k}_s{sv}"], r[f"{k}_s{sv}_kept"] = v, kept(v, c.get(k))
            rows[fam] = r
            bars = j["baselines"]
        if not rows:
            continue
        for b in ("prior", "centre", "uniform"):
            rows[f"bar_{b}"] = {"sauc_obj_class": bars.get(f"{b}_sauc_obj"), "sauc_obj_class_ci95": bars.get(f"{b}_sauc_obj_ci95"),
                                "sauc_obj_concept": bars.get(f"{b}_sauc_obj"), "sauc_part": bars.get(f"{b}_sauc_part")}
        if "part_prior_sauc_part" in bars:
            rows["bar_part_prior"] = {"sauc_part": bars["part_prior_sauc_part"], "n_sauc_part_pairs": bars.get("n_sauc_part_pairs_bars")}
        fams = [f for f in FAMS[ds] if f in rows]
        rank = {}
        for a_, b_ in (("sauc_obj_concept", "concept_iou"), ("sauc_obj_concept", "concept_prec_iou"), ("sauc_obj_class", "class_iou"),
                       ("sauc_obj_class", "class_prec_iou"), ("sauc_part", "locality"), ("sauc_obj_concept", "locality")):
            x = [rows[f].get(a_) for f in fams]; y = [rows[f].get(b_) for f in fams]
            if None in x or None in y or len(fams) < 3:
                continue
            rank[f"{a_}~{b_}"] = {"tau": float(kendalltau(x, y)[0]),
                                  "order_" + a_: sorted(fams, key=lambda f: -rows[f][a_]), "order_" + b_: sorted(fams, key=lambda f: -rows[f][b_])}
        out[ds] = {"rows": rows, "ranking": rank}
        part = ds == "cub"
        head = ["model", "class sAUC", "concept sAUC"] + (["part sAUC (pairs)"] if part else [])
        for sv in ("3", "5"):
            head += [f"s{sv} class (kept)", f"s{sv} concept (kept)"] + ([f"s{sv} part (kept)"] if part else [])
        md += [f"## {ds}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for f, r in rows.items():
            nm = NAMES.get(f, f.replace("bar_", "bar: ").replace("centre", "centre σ56").replace("part_prior", "part prior"))
            cells = [nm, f"{f3(r.get('sauc_obj_class'))} ± {f3(r.get('sauc_obj_class_ci95'))}" if r.get("sauc_obj_class_ci95") is not None else f3(r.get("sauc_obj_class")),
                     f"{f3(r.get('sauc_obj_concept'))} ± {f3(r.get('sauc_obj_concept_ci95'))}" if r.get("sauc_obj_concept_ci95") is not None else f3(r.get("sauc_obj_concept"))]
            if part:
                cells.append(f"{f3(r.get('sauc_part'))} ({r.get('n_sauc_part_pairs', '–')})")
            for sv in ("3", "5"):
                for k in ("sauc_obj_class", "sauc_obj_concept") + (("sauc_part",) if part else ()):
                    v, kp = r.get(f"{k}_s{sv}"), r.get(f"{k}_s{sv}_kept")
                    cells.append("–" if v is None else f"{v:.3f} ({kp:.0%})" if kp is not None else f"{v:.3f}")
            md.append("| " + " | ".join(cells) + " |")
        md.append("")
        for k, v in rank.items():
            a_, b_ = k.split("~")
            md.append(f"- ranking {a_} vs {b_}: Kendall τ = {v['tau']:.2f}; {a_}: "
                      + " > ".join(NAMES[f] for f in v['order_' + a_]) + f"; {b_}: " + " > ".join(NAMES[f] for f in v['order_' + b_]))
        md.append("")
    (HERE / "sauc_summary.json").write_text(json.dumps(out, indent=1))
    (HERE / "sauc_summary.md").write_text("\n".join(md))
    print("\n".join(md))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--datasets", default="cub,imagenet,skincon,derm7pt")
    a = ap.parse_args()
    if not a.summary_only:
        tasks = []
        for ds in a.datasets.split(","):
            if not (HERE / ds / "gt.pt").exists():
                print(f"[sauc] {ds}: no gt.pt, skipped", flush=True)
                continue
            for jp in sorted((HERE / ds).glob("*/localization.json")):
                if (jp.parent / "maps" / "clean.pt").exists():
                    tasks.append((ds, jp.parent.name))
        # base families first so the headline rows land early
        tasks.sort(key=lambda t: (t[1] not in FAMS[t[0]] + ["legrad_random"], t))
        for ds in sorted({t[0] for t in tasks}):
            try:
                CM.load_gt_sauc(ds)          # negatives once, inherited by the forked workers
            except Exception:  # noqa: BLE001
                print(f"[sauc] {ds}: gt / negatives failed\n{traceback.format_exc()}", flush=True)
                tasks = [t for t in tasks if t[0] != ds]
        print(f"[sauc] {len(tasks)} map sets", flush=True)
        with mp.get_context("fork").Pool(a.procs) as pool:
            for ds, fam, wrote, err in pool.imap_unordered(_work, tasks):
                print(f"[sauc] done {ds}/{fam} wrote={wrote}" + (f"\n{err}" if err else ""), flush=True)
    summarize()


if __name__ == "__main__":
    main()

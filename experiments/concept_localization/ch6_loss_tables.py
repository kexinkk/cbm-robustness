"""Ch 6 loss tables: prediction loss, grounding loss and reliance per model and severity (2026-11-08).

Column orders follow the thesis tables (`tab:rq3:loss`, `tab:rq3:dirb`, `tab:rq3:skin`).

Population: the localization images of each dataset (CUB 1,000 test, ImageNet 1,000 val, Derm7pt 395 test;
object sAUC on Derm7pt is over the 310 images with a kept SAM2 pseudo-lesion mask). Cell (t, s) = corruption t at
severity s; a severity value is the mean over the ten corruptions.

  prediction loss   F    = |{i : pred_cl(i) = y(i), pred_co(i) != y(i)}| / |{i : pred_cl(i) = y(i)}|
                           from `pred` / `y` of `<ds>/<fam>/maps/clean.pt` and `maps/<cell>.pt` (Ch 4 eq:rq1:flip on
                           these images). Same denominator in every cell, so the severity mean equals the pooled share.
  grounding loss    L_G  = 1 - (m_co - m_0) / (m_cl - m_0)
                           m = object sAUC of the class map (`sauc_obj_class`, m_0 = 0.5), locality of the five
                           cited concept maps (`locality`, m_0 = `baselines.prior_locality`), part sAUC (`sauc_part`,
                           m_0 = 0.5, App F); Derm7pt object sAUC vs the pseudo-lesion mask with m_0 =
                           `baselines.prior_sauc_obj` (the prior map's sAUC on those masks). L_G is linear in m_co, so
                           L_G of the severity mean = mean of the per-cell L_G. Reported as "--" (null) where the
                           clean margin m_cl - m_0 <= 0.01 (thesis-wide dash rule, proposal §6).
  reliance          R    = E max(p_y - p'_y, 0) / p_y  (`AD`, the average drop of Chattopadhyay et al.).
  1 - AD                 stored per model as `one_minus_AD` (clean, severities 1..5) for fig ch6_reliance.pdf
                           (author decision 2026-11-09; the md tables keep R = AD).
  anchored part sAUC     (Package D2, 2026-11-09) `anchored_part_sauc.sauc_part_anchored` of localization.json
                           (compute_metrics.py --anchored-only): per (image, direction-A slot) the clean anchor part
                           l* (largest IoU of the clean active region, fallback largest mean map value), sAUC of the
                           raw map with positives l*, negatives = same part group in other images; m_0 = 0.5. The
                           main part-level quantity; locality moves to App F. Clean value selected on the clean map.
  Delta m                = m_cl - m_co in metric points (D1), next to every L_G.
  corruption split (D3)  content-preserving = fog, gaussian_noise, jpeg_compression, motion_blur, salt_and_pepper;
                           pixel-removing = patch_masking, sparse_random_occlusion, row_column_dropout,
                           structured_pixel_dropout (random_pixel_dropout is in neither list of the spec; reported
                           alone as `random_pixel_dropout`). F, Delta m, L_G = means over the group's cells.
  retained share         = |E_pred^co ∩ E_true^cl| / 5 (direction B, read from `direction_b_summary.json`).

ImageNet locality comes from `partimagenet/<fam>/localization.json` (Package A, E12) and is null until that file
exists; the script picks it up on the next run (different population: PartImageNet val+test minus the 50k pool).

  random reference       (added 2026-11-11) block
                           `random_reference`: CUB, LeGrad along five fixed random z-directions (seed 0; `legrad_random`,
                           class map = a sixth random direction) as the reference instead of m_0 = 0.5:
                           L_G^rand(s) = 1 - (m_co_model(s) - m_co_rand(s)) / (m_cl_model - m_cl_rand), object level
                           (`sauc_obj_class`) and part level (anchored part sAUC); null where the clean margin over the
                           random reference is <= 0.01 (dash rule). Also merged into cub/legrad_random/localization.json
                           as `grounding_loss_m0_0.5` (m_cl, m_co, Delta m, L_G of the random map itself).

Writes `ch6_loss_summary.json` and `ch6_loss_summary.md` next to this file. CPU only, ~1 min (mmap loads).
Usage: python experiments/concept_localization/ch6_loss_tables.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CORR10 = ["motion_blur", "gaussian_noise", "jpeg_compression", "fog", "random_pixel_dropout", "salt_and_pepper",
          "sparse_random_occlusion", "patch_masking", "row_column_dropout", "structured_pixel_dropout"]
SEVS = (1, 2, 3, 4, 5)
TABLE_SEVS = (3, 5)
MARGIN_MIN = 0.01
DEPLOYED = ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"]
APPF_ROWS = ["salfcbm_legrad", "slcbm_legrad", "legrad_random"]
MODELS = {"cub": DEPLOYED + APPF_ROWS, "imagenet": [f for f in DEPLOYED if f != "slcbm"], "derm7pt": DEPLOYED}
NAME = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "cfm": "CFM", "salfcbm": "SALF-CBM", "slcbm": "SL-CBM",
        "salfcbm_legrad": "SALF-CBM LeGrad (App F)", "slcbm_legrad": "SL-CBM LeGrad (App F)",
        "legrad_random": "random-direction LeGrad (App F)"}
MAP = {"dcbm": "LeGrad", "lfcbm": "LeGrad", "pcbm": "LeGrad", "cfm": "native", "salfcbm": "native",
       "slcbm": "native", "salfcbm_legrad": "LeGrad", "slcbm_legrad": "LeGrad", "legrad_random": "LeGrad"}


def _load(p: Path) -> dict:
    try:
        return torch.load(p, map_location="cpu", mmap=True)
    except Exception:
        return torch.load(p, map_location="cpu")


def prediction_loss(ds: str, fam: str) -> dict:
    """Per-cell and per-severity F on the localization population; None if the model has no clean-correct image."""
    root = HERE / ds / fam / "maps"
    cl = _load(root / "clean.pt")
    ok = cl["pred"] == cl["y"]
    out = {"n": int(len(cl["y"])), "n_clean_correct": int(ok.sum()), "acc_clean_maps": float(ok.float().mean()),
           "cells": {}, "per_severity": {}, "missing_cells": []}
    for t in CORR10:
        for s in SEVS:
            p = root / f"{t}_s{s}.pt"
            if not p.exists():
                out["missing_cells"].append(f"{t}_s{s}"); continue
            co = _load(p)
            assert list(co["ids"]) == list(cl["ids"]) and torch.equal(co["y"], cl["y"]), f"order mismatch {p}"
            out["cells"][f"{t}_s{s}"] = (float((ok & (co["pred"] != co["y"])).sum()) / int(ok.sum())
                                          if int(ok.sum()) else None)
    for s in SEVS:
        v = [out["cells"].get(f"{t}_s{s}") for t in CORR10]
        out["per_severity"][str(s)] = None if any(x is None for x in v) else sum(v) / len(v)
    return out


def _num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def gloss(m_cl, m_co, m0):
    """(L_G, margin); L_G None where the clean margin is <= MARGIN_MIN or an input is missing."""
    if m_cl is None or m_co is None or m0 is None:
        return None, None if m_cl is None or m0 is None else m_cl - m0
    margin = m_cl - m0
    return (1 - (m_co - m0) / margin if margin > MARGIN_MIN else None), margin


def metric_block(loc: dict, key: str, m0, sevs=SEVS) -> dict:
    cl = _num(loc["clean"].get(key))
    b = {"clean": cl, "m0": m0, "margin": None if cl is None or m0 is None else cl - m0, "sev": {}, "L_G": {},
         "delta": {}}
    for s in sevs:
        co = _num(loc["per_severity_mean"].get(str(s), {}).get(key))
        b["sev"][str(s)] = co
        b["L_G"][str(s)] = gloss(cl, co, m0)[0]
        b["delta"][str(s)] = None if cl is None or co is None else cl - co
    b["cells"] = {c: _num(v.get(key)) for c, v in loc.get("cells", {}).items() if c != "clean"}
    return b


GROUPS = {"content_preserving": ["fog", "gaussian_noise", "jpeg_compression", "motion_blur", "salt_and_pepper"],
          "pixel_removing": ["patch_masking", "sparse_random_occlusion", "row_column_dropout", "structured_pixel_dropout"],
          "random_pixel_dropout": ["random_pixel_dropout"]}
SPLIT_METRICS = ("sauc_obj_class", "locality", "sauc_part_anchored")


def anchored_block(loc: dict, source: str) -> dict | None:
    """D2 block of a localization.json as a metric_block (m_0 = 0.5) + pair counts; None if not computed yet."""
    a = loc.get("anchored_part_sauc")
    if a is None:
        return None
    b = metric_block({"clean": a["clean"], "per_severity_mean": a["per_severity_mean"], "cells": a["cells"]},
                     "sauc_part_anchored", 0.5)
    b.update(source=source + " anchored_part_sauc", n_pairs=a["clean"]["n_pairs"], n_images=a["clean"]["n_images"],
             clean_ci95=a["clean"]["sauc_part_anchored_ci95"], clean_img_mean=a["clean"]["sauc_part_anchored_img_mean"],
             n_fallback_anchor=a.get("n_fallback_anchor"), protocol=a["protocol"])
    return b


def split_block(e: dict) -> dict:
    """D3: per corruption group and severity 3 / 5: F, metric value, Delta m and L_G (means over the group's cells)."""
    out = {}
    for g, corrs in GROUPS.items():
        out[g] = {}
        for s in TABLE_SEVS:
            cells = [f"{t}_s{s}" for t in corrs]
            r = {}
            fv = [e["F"]["cells"].get(c) for c in cells] if e.get("F") else [None]
            r["F"] = None if any(v is None for v in fv) else sum(fv) / len(fv)
            for m in SPLIT_METRICS:
                b = e.get(m)
                if b is None:
                    continue
                v = [b["cells"].get(c) for c in cells]
                co = None if any(x is None for x in v) else sum(v) / len(v)
                r[m] = {"co": co, "delta": None if co is None or b["clean"] is None else b["clean"] - co,
                        "L_G": gloss(b["clean"], co, b["m0"])[0]}
            out[g][str(s)] = r
    return out


def model_entry(ds: str, fam: str, missing: list) -> dict:
    p = HERE / ds / fam / "localization.json"
    loc = json.loads(p.read_text())
    bl = loc.get("baselines", {})
    e = {"model": NAME[fam], "map": MAP[fam], "source": str(p.relative_to(HERE)), "n": loc["clean"].get("n"),
         "acc": {"clean": _num(loc["clean"].get("acc"))}, "AD": {"clean": _num(loc["clean"].get("AD"))},
         "class_rho_vs_clean": {}}
    for s in SEVS:
        ps = loc["per_severity_mean"].get(str(s), {})
        e["acc"][str(s)] = _num(ps.get("acc"))
        e["AD"][str(s)] = _num(ps.get("AD"))
        e["class_rho_vs_clean"][str(s)] = _num(ps.get("class_rho_vs_clean"))
    # 1 - AD per author decision 2026-11-09 (fig ch6_reliance.pdf); the tables keep the AD column as R
    e["one_minus_AD"] = {k: (None if v is None else 1 - v) for k, v in e["AD"].items()}
    if fam == "legrad_random":   # no head: random directions, acc 0 and AD NaN by construction
        e["F"] = None
        e["note"] = "random directions, no classification head: top-1, F and R undefined"
    else:
        e["F"] = prediction_loss(ds, fam)
        if e["F"]["missing_cells"]:
            missing.append(f"{ds}/{fam}/maps: {len(e['F']['missing_cells'])} cells missing")
    if ds == "derm7pt":
        e["sauc_obj_class"] = metric_block(loc, "sauc_obj_class", _num(bl.get("prior_sauc_obj")))
        e["sauc_obj_class"]["m0_key"] = "baselines.prior_sauc_obj (prior map's sAUC on the SAM2 pseudo-lesion masks)"
        e["sauc_obj_class"]["L_G_vs_0.5"] = metric_block(loc, "sauc_obj_class", 0.5)["L_G"]
        return e
    e["sauc_obj_class"] = metric_block(loc, "sauc_obj_class", 0.5)
    if ds == "cub":
        e["locality"] = metric_block(loc, "locality", _num(bl.get("prior_locality")))
        e["locality"]["m0_key"] = "baselines.prior_locality"
        e["locality"]["source"] = e["source"]
        e["sauc_part"] = metric_block(loc, "sauc_part", 0.5)
        e["sauc_part_anchored"] = anchored_block(loc, e["source"])
        if e["sauc_part_anchored"] is None:
            missing.append(f"{ds}/{fam}: anchored_part_sauc not computed yet")
    else:   # ImageNet: part locality from PartImageNet (Package A / E12)
        pp = HERE / "partimagenet" / fam / "localization.json"
        if pp.exists():
            pl = json.loads(pp.read_text())
            e["locality"] = metric_block(pl, "locality", _num(pl.get("baselines", {}).get("prior_locality")))
            e["locality"]["m0_key"] = "partimagenet baselines.prior_locality"
            e["locality"]["source"] = str(pp.relative_to(HERE))
            e["locality"]["n"] = pl["clean"].get("n")
            e["sauc_part_anchored"] = anchored_block(pl, str(pp.relative_to(HERE)))
            if e["sauc_part_anchored"] is None:
                missing.append(f"partimagenet/{fam}: anchored_part_sauc not computed yet")
        else:
            e["locality"] = None
            e["sauc_part_anchored"] = None
            missing.append(f"partimagenet/{fam}/localization.json absent (Package A pending): ImageNet locality null")
    return e


def imagenet_legrad_rows(inet: dict, missing: list) -> dict:
    """App F open markers on the ImageNet panel: LeGrad on SALF-CBM, locality from PartImageNet if that pass exists.
    F is the deployed SALF-CBM's F on the 1,000 ImageNet images (same head, same predictions)."""
    out = {}
    pp = HERE / "partimagenet" / "salfcbm_legrad" / "localization.json"
    if not pp.exists():
        missing.append("partimagenet/salfcbm_legrad/localization.json absent: no LeGrad-on-SALF-CBM marker on ImageNet")
        return out
    pl = json.loads(pp.read_text())
    loc = metric_block(pl, "locality", _num(pl.get("baselines", {}).get("prior_locality")))
    loc.update(m0_key="partimagenet baselines.prior_locality", source=str(pp.relative_to(HERE)), n=pl["clean"].get("n"))
    out["salfcbm_legrad"] = {"model": NAME["salfcbm_legrad"], "map": "LeGrad", "F": inet["salfcbm"]["F"],
                             "F_source": "imagenet/salfcbm/maps (deployed head)", "locality": loc,
                             "sauc_part_anchored": anchored_block(pl, str(pp.relative_to(HERE)))}
    return out


def evidence_on_object() -> dict:
    d = json.loads((HERE / "cub" / "evidence_2x2.json").read_text())
    out = {"rule": d["rule"], "population": d["population"], "families": {}}
    for fam, v in d["families"].items():
        cc = v["clean_correct"]
        out["families"][fam] = {k: {"on_bird": cc[k]["on_bird"], "on_bird_given_right": cc[k]["on_bird_given_right"],
                                    "on_bird_given_wrong": cc[k]["on_bird_given_wrong"], "n": cc[k]["n"]}
                                for k in ("clean", "sev3", "sev5") if k in cc}
    return out


def direction_b() -> dict:
    d = json.loads((HERE / "direction_b_summary.json").read_text())
    out = {}
    for fam in DEPLOYED:
        out[fam] = {}
        for s in TABLE_SEVS:
            r = d[fam]["per_severity"][f"s{s}"]
            out[fam][str(s)] = {"acc": r["acc_B"], "retained_share": r["share_retained"],
                                "sauc_retained": r["B_retained"]["sauc"], "sauc_new": r["B_new"]["sauc"],
                                "sauc_dirA_same_images": r["A_all"]["sauc"],
                                "auroc_retention": r["auroc_clean_sauc_retention"], "n_cells": r["n_cells"]}
    return out


REL_MODELS = DEPLOYED + ["salfcbm_legrad", "slcbm_legrad"]
REL_LEVELS = {"object": "sauc_obj_class", "part": "sauc_part_anchored"}


def random_reference(cub: dict) -> dict:
    """Package E (2026-11-11): grounding loss relative to the corrupted random-direction LeGrad reference (CUB)."""
    rnd = cub["legrad_random"]
    out = {"definition": "L_G^rand(s) = 1 - (m_co_model(s) - m_co_rand(s)) / (m_cl_model - m_cl_rand); null where "
                         f"m_cl_model - m_cl_rand <= {MARGIN_MIN}",
           "reference": "cub/legrad_random: LeGrad along 5 fixed random z-directions (seed 0, run_maps_local_legrad.py "
                        "run_random), same 1,000 images, all 50 cells; object level = its class map (a sixth random "
                        "direction, sauc_obj_class), part level = anchored part sAUC of the five direction maps",
           "levels": REL_LEVELS, "random": {}, "models": {}}
    for lvl, key in REL_LEVELS.items():
        b = rnd[key]
        out["random"][lvl] = {"clean": b["clean"], "sev": b["sev"], "delta": b["delta"], "L_G_vs_0.5": b["L_G"]}
    out["random"]["object_concept_maps"] = {
        "note": "object sAUC of the five direction maps (sauc_obj_concept); not used in L_G^rand (models use the class map)",
        "clean": _num(json.loads((HERE / "cub" / "legrad_random" / "localization.json").read_text())["clean"]
                      .get("sauc_obj_concept"))}
    for fam in REL_MODELS:
        e = cub[fam]
        m = {"model": e["model"], "map": e["map"], "F": e["F"]["per_severity"] if e["F"] else None}
        for lvl, key in REL_LEVELS.items():
            b, rb = e[key], out["random"][lvl]
            margin = None if b is None or b["clean"] is None else b["clean"] - rb["clean"]
            lr = {}
            for s in SEVS:
                co, rco = (b["sev"][str(s)] if b else None), rb["sev"][str(s)]
                lr[str(s)] = (None if margin is None or margin <= MARGIN_MIN or co is None or rco is None
                              else 1 - (co - rco) / margin)
            m[lvl] = {"clean": b["clean"] if b else None, "sev": b["sev"] if b else None,
                      "margin_vs_random": margin, "L_G_vs_0.5": b["L_G"] if b else None, "L_G_vs_random": lr}
        out["models"][fam] = m
    return out


def write_random_block(rr: dict) -> None:
    """Merge `grounding_loss_m0_0.5` into cub/legrad_random/localization.json (no existing key changes)."""
    jp = HERE / "cub" / "legrad_random" / "localization.json"
    res = json.loads(jp.read_text())
    res["grounding_loss_m0_0.5"] = {
        "written": "2026-11-11 ch6_loss_tables.py (Package E)",
        "note": "per severity (mean over the ten corruptions): m_cl, m_co, Delta m = m_cl - m_co, L_G with m_0 = 0.5; "
                "object = sauc_obj_class (class map = sixth random direction), part = anchored_part_sauc",
        **{lvl: {"m_cl": v["clean"], "m_co": v["sev"], "delta": v["delta"], "L_G": v["L_G_vs_0.5"]}
           for lvl, v in rr["random"].items() if lvl in REL_LEVELS}}
    jp.write_text(json.dumps(res, indent=1))


def md_random(rr: dict, s) -> list[str]:
    s = str(s)
    hdr = ["model", "map", f"$F$ sev {s}", "object clean", "object margin vs random", "$L_G$ object vs 0.5",
           "$L_G$ object vs random", "part clean", "part margin vs random", "$L_G$ part vs 0.5", "$L_G$ part vs random"]
    rows = []
    for fam, m in rr["models"].items():
        o, p = m["object"], m["part"]
        rows.append([m["model"], m["map"], f3(m["F"][s]) if m["F"] else "--", f3(o["clean"]), f3(o["margin_vs_random"]),
                     f3(o["L_G_vs_0.5"][s]), f3(o["L_G_vs_random"][s]), f3(p["clean"]), f3(p["margin_vs_random"]),
                     f3(p["L_G_vs_0.5"][s]), f3(p["L_G_vs_random"][s])])
    ro, rp = rr["random"]["object"], rr["random"]["part"]
    rows.append(["random-direction LeGrad (reference)", "LeGrad", "--", f3(ro["clean"]), "", f3(ro["L_G_vs_0.5"][s]),
                 f"m_co {f3(ro['sev'][s])}", f3(rp["clean"]), "", f3(rp["L_G_vs_0.5"][s]), f"m_co {f3(rp['sev'][s])}"])
    return table(hdr, rows)


# ---------------------------------------------------------------- markdown
def f3(x):
    return "--" if x is None else f"{x:.3f}"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


def _rel(x):
    return None if x is None else 1 - x


def md_loss(ds, ents, s, floor_loc):
    """tab:rq3:loss (D1/D2 order): top-1, F, object sAUC clean / Delta / L_G, anchored part sAUC clean / Delta / L_G /
    pairs, R = 1 - AD clean / sev."""
    s = str(s)
    pin = " (PartImageNet)" if ds == "imagenet" else ""
    hdr = ["model", "map", "top-1 clean `clean.acc`", "$F$ `maps/{clean,<cell>}.pt: pred,y`",
           "object sAUC clean `clean.sauc_obj_class`", f"$\\Delta$ sAUC `clean - per_severity_mean.{s}`", "$L_G$(sAUC) $m_0{=}0.5$",
           f"anchored part sAUC clean{pin} `anchored_part_sauc.clean.sauc_part_anchored`",
           f"$\\Delta$ anchored `clean - anchored_part_sauc.per_severity_mean.{s}`", "$L_G$(anchored) $m_0{=}0.5$",
           "pairs `anchored_part_sauc.clean.n_pairs`", "$R$ clean `1 - clean.AD`", f"$R$ sev {s} `1 - per_severity_mean.{s}.AD`"]
    rows = []
    for fam, e in ents.items():
        an = e.get("sauc_part_anchored")
        rows.append([e["model"], e["map"], f3(e["acc"]["clean"]) if fam != "legrad_random" else "--",
                     f3(e["F"]["per_severity"][s]) if e["F"] else "--",
                     f3(e["sauc_obj_class"]["clean"]), f3(e["sauc_obj_class"]["delta"][s]), f3(e["sauc_obj_class"]["L_G"][s]),
                     f3(an["clean"]) if an else "--", f3(an["delta"][s]) if an else "--", f3(an["L_G"][s]) if an else "--",
                     str(an["n_pairs"]) if an else "--",
                     f3(_rel(e["AD"]["clean"])), f3(_rel(e["AD"][s]))])
    rows.append(["floor $m_0$", "", "", "", "0.500", "", "", "0.500", "", "", "", "", ""])
    return table(hdr, rows)


def md_extra(ds, ents, s, onobj):
    s = str(s)
    hdr = ["model", f"top-1 sev {s} `per_severity_mean.{s}.acc`", f"object sAUC sev {s} `per_severity_mean.{s}.sauc_obj_class`",
           f"anchored sev {s} `anchored_part_sauc.per_severity_mean.{s}`",
           "locality clean `clean.locality`" + (" (PartImageNet)" if ds == "imagenet" else ""),
           f"locality sev {s} `per_severity_mean.{s}.locality`", f"$\\Delta$ locality `clean - sev`",
           "$L_G$(loc) $m_0$=`baselines.prior_locality`", f"locality margin `clean.locality - m_0`",
           f"$\\rho$ class map sev {s} `per_severity_mean.{s}.class_rho_vs_clean`"]
    if ds == "cub":
        hdr += ["part sAUC clean `clean.sauc_part`", f"part sAUC sev {s} `per_severity_mean.{s}.sauc_part`",
                "$L_G$(part sAUC) $m_0{=}0.5$", "on-object clean `evidence_2x2 clean_correct.clean.on_bird`",
                f"on-object sev {s} `clean_correct.sev{s}.on_bird`", f"on-object given wrong `clean_correct.sev{s}.on_bird_given_wrong`"]
    rows = []
    for fam, e in ents.items():
        lc = e["locality"]
        an = e.get("sauc_part_anchored")
        r = [e["model"], f3(e["acc"][s]) if fam != "legrad_random" else "--", f3(e["sauc_obj_class"]["sev"][s]),
             f3(an["sev"][s]) if an else "--", f3(lc["clean"]) if lc else "--",
             f3(lc["sev"][s]) if lc else "--", f3(lc["delta"][s]) if lc else "--", f3(lc["L_G"][s]) if lc else "--",
             f3(lc["margin"]) if lc else "--", f3(e["class_rho_vs_clean"][s])]
        if ds == "cub":
            sp, ob = e["sauc_part"], onobj["families"].get(fam)
            r += [f3(sp["clean"]), f3(sp["sev"][s]), f3(sp["L_G"][s]),
                  f3(ob["clean"]["on_bird"]) if ob else "--", f3(ob[f"sev{s}"]["on_bird"]) if ob else "--",
                  f3(ob[f"sev{s}"]["on_bird_given_wrong"]) if ob else "--"]
        rows.append(r)
    return table(hdr, rows)


def md_skin(ents, s):
    s = str(s)
    hdr = ["model", "$R$ clean `1 - clean.AD`", f"$R$ sev {s} `1 - per_severity_mean.{s}.AD`",
           "object sAUC clean `clean.sauc_obj_class`", f"object sAUC sev {s} `per_severity_mean.{s}.sauc_obj_class`",
           "(extra) top-1 clean `clean.acc`", f"$F$ sev {s}", "margin vs floor", "$L_G$ $m_0$=`baselines.prior_sauc_obj`"]
    rows = []
    floor = None
    for fam, e in ents.items():
        b = e["sauc_obj_class"]; floor = b["m0"]
        rows.append([e["model"], f3(_rel(e["AD"]["clean"])), f3(_rel(e["AD"][s])), f3(b["clean"]), f3(b["sev"][s]),
                     f3(e["acc"]["clean"]), f3(e["F"]["per_severity"][s]), f3(b["margin"]), f3(b["L_G"][s])])
    rows.append(["floor: prior map `baselines.prior_sauc_obj`", "", "", f3(floor), "", "", "", "", ""])
    return table(hdr, rows)


def md_split(ds, ents, s):
    """tab:app:rq3:split: per corruption group F, Delta m, L_G for object sAUC, locality, anchored part sAUC."""
    s = str(s)
    hdr = ["model", "group", "$F$", "$\\Delta$ sAUC", "$L_G$(sAUC)", "$\\Delta$ loc", "$L_G$(loc)", "$\\Delta$ anchored",
           "$L_G$(anchored)"]
    rows = []
    for fam, e in ents.items():
        if fam == "legrad_random" or not e.get("split"):
            continue
        for g in GROUPS:
            r = e["split"][g][s]
            cell = lambda m, k: f3(r[m][k]) if m in r else "--"
            rows.append([e["model"], g.replace("_", "-"), f3(r["F"]), cell("sauc_obj_class", "delta"),
                         cell("sauc_obj_class", "L_G"), cell("locality", "delta"), cell("locality", "L_G"),
                         cell("sauc_part_anchored", "delta"), cell("sauc_part_anchored", "L_G")])
    return table(hdr, rows)


def md_dirb(db, s):
    s = str(s)
    hdr = [f"model (sev {s})", f"top-1 `per_severity.s{s}.acc_B`", "retained share `share_retained`",
           "object sAUC retained `B_retained.sauc`", "object sAUC new `B_new.sauc`",
           "object sAUC direction A, same images `A_all.sauc`", "retention AUROC (pooled) `auroc_clean_sauc_retention`"]
    rows = [[NAME[f], f3(r["acc"]), f3(r["retained_share"]), f3(r["sauc_retained"]), f3(r["sauc_new"]),
             f3(r["sauc_dirA_same_images"]), f3(r["auroc_retention"])] for f, r in ((f, db[f][s]) for f in DEPLOYED)]
    return table(hdr, rows)


def main():
    missing: list[str] = []
    out = {"meta": {"written": "2026-11-08, D1-D3 2026-11-09", "script": "experiments/concept_localization/ch6_loss_tables.py",
                    "definitions": "see script docstring; proposal 19_ch6_revision_proposal.md §2",
                    "dash_rule": f"L_G null where clean margin <= {MARGIN_MIN}",
                    "severity_value": "mean over the ten corruptions (per_severity_mean)",
                    "derm7pt_source": "post-mask localization.json (sauc keys vs SAM2 pseudo-lesion mask, 310 images); "
                                      "localization.pre_masks.json has no sauc keys and is not used"},
           "datasets": {}}
    for ds, fams in MODELS.items():
        out["datasets"][ds] = {f: model_entry(ds, f, missing) for f in fams}
    out["imagenet_partimagenet_appf"] = imagenet_legrad_rows(out["datasets"]["imagenet"], missing)
    for ds in ("cub", "imagenet"):
        for e in out["datasets"][ds].values():
            e["split"] = split_block(e)
    out["random_reference"] = random_reference(out["datasets"]["cub"])
    write_random_block(out["random_reference"])
    out["on_object_share_cub"] = evidence_on_object()
    out["direction_b_cub"] = direction_b()
    out["meta"]["missing"] = missing
    (HERE / "ch6_loss_summary.json").write_text(json.dumps(out, indent=1))

    L = ["# Ch 6 loss tables (2026-11-08; D1-D3 2026-11-09)", "",
         "Written by `ch6_loss_tables.py` (formulas in its docstring). Severity value = mean over the ten corruptions. "
         "Sources: `<ds>/<fam>/localization.json` keys in the headers; $F$ from `pred` / `y` of `<ds>/<fam>/maps/clean.pt` "
         "and `maps/<cell>.pt` (share of clean-correct images whose prediction turns wrong, on the localization images). "
         "$L_G = 1-(m^{co}-m_0)/(m^{cl}-m_0)$, \"--\" where the clean margin $m^{cl}-m_0 \\le 0.01$ (or the input does not exist). "
         "$\\Delta m = m^{cl} - m^{co}$ in metric points. $R = 1 -$ AD (reliance). Anchored part sAUC (D2): the clean value "
         "is selected on the clean map (the anchor part is chosen there), so it is optimistic for clean and unbiased for "
         "the corrupted-vs-clean comparison; floor 0.5 by construction.", ""]
    for ds in ("cub", "imagenet"):
        ents = out["datasets"][ds]
        floor_loc = next((e["locality"]["m0"] for e in ents.values() if e.get("locality")), None)
        for s in TABLE_SEVS:
            L += [f"## {ds} · `tab:rq3:loss` · severity {s}", ""] + md_loss(ds, ents, s, floor_loc) + [""]
            L += [f"App F columns ({ds}, severity {s}):", ""] + md_extra(ds, ents, s, out["on_object_share_cub"]) + [""]
        for s in TABLE_SEVS:
            L += [f"## {ds} · `tab:app:rq3:split` · severity {s}", "",
                  "Means over the group's cells (content-preserving 5, pixel-removing 4; random_pixel_dropout is in "
                  "neither list of the spec and is shown alone). Sources: `cells.<cell>` of localization.json, "
                  "`anchored_part_sauc.cells.<cell>`, per-cell $F$.", ""] + md_split(ds, ents, s) + [""]
        if ds == "imagenet" and floor_loc is None:
            L += ["ImageNet locality: `partimagenet/<fam>/localization.json` not on disk yet (Package A); cells \"--\".", ""]
    for s in TABLE_SEVS:
        L += [f"## derm7pt · `tab:rq3:skin` · severity {s}", "",
              "Object sAUC of the class map against the SAM2 pseudo-lesion mask (post-mask `localization.json`, 310 of 395 "
              "images with a kept mask); $R$ and $F$ over all 395.", ""] + md_skin(out["datasets"]["derm7pt"], s) + [""]
    for s in TABLE_SEVS:
        L += [f"## cub · `tab:rq3:dirb` · severity {s}", "", "From `direction_b_summary.json` `<fam>.per_severity.s"
              f"{s}`.", ""] + md_dirb(out["direction_b_cub"], s) + [""]
    for s in TABLE_SEVS:
        L += [f"## cub · `tab:app:rq3:randomref` · severity {s}", "",
              "Grounding loss against the corrupted random-direction LeGrad reference (Package E): "
              "$L_G^{\\mathrm{rand}} = 1 - (m^{co}_{model} - m^{co}_{rand}) / (m^{cl}_{model} - m^{cl}_{rand})$, "
              "\"--\" where the clean margin over the random reference is $\\le 0.01$. Object = class-map object sAUC "
              "(random: a sixth random direction), part = anchored part sAUC. Source `random_reference`.", ""] \
            + md_random(out["random_reference"], s) + [""]
    L += ["## Missing inputs", ""] + ([f"- {m}" for m in missing] or ["- none"]) + [""]
    (HERE / "ch6_loss_summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()

"""Per-concept corruption-robustness leaderboard — runner (no GPU).

Reads the cached corruption-propagation per-image dumps and the clean baseline
cache, computes the per-concept metrics in
``analysis/concept_retention.py``, and writes:

    experiments/concept_retention/imagenet/leaderboard.json
    experiments/concept_retention/imagenet/coverage.csv
    experiments/concept_retention/imagenet/summary.json

Two coverage tiers (decision doc §6.6), surfaced explicitly in ``coverage``:
  * **shift** — top-1 argmax only → all 10×5 cells.
  * **retention / intrusion / rank-drift / φ-drift** — need full L2, which is
    dumped for the 5 severity-5 cells (PoC). Cells are auto-detected by the
    presence of a ``concept_acts`` key, so a future ``--dump-stage-tensors``
    re-dump lifts coverage with no code change.

Pure CPU; runs in-kernel / on the login node. Re-run by deleting the output dir.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from cbm.dcbm.concept_retention import (
    contribution_drift_per_concept,
    intrusion_per_concept,
    rank_drift_per_concept,
    ratio,
    retention_per_concept,
    top1_shift_per_concept,
)
from cbm.dcbm.analysis import load_per_image_cell
from datasets.paths import CHECKPOINT_DIR
from cbm.dcbm.persistence import load_cbm_artifacts

HERE = Path(__file__).resolve().parent


def _as_id_list(ids) -> list:
    return ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)


def _load_clean_cache(ckpt_dir: Path, clean_sub: str) -> dict:
    d = ckpt_dir / clean_sub
    acts = torch.load(d / "concept_act.pt", map_location="cpu").float()
    ids = _as_id_list(torch.load(d / "image_ids.pt", map_location="cpu"))
    return {"acts": acts, "pos": {iid: i for i, iid in enumerate(ids)}}


def _align_clean(clean: dict, cell_ids: list) -> torch.Tensor:
    """Gather clean L2 rows in the cell's image order."""
    idx = torch.tensor([clean["pos"][i] for i in cell_ids], dtype=torch.long)
    return clean["acts"].index_select(0, idx)


def run(cfg: dict) -> dict:
    ckpt_dir = CHECKPOINT_DIR / cfg["checkpoint"]
    out_dir = HERE / cfg["dataset"]
    out_dir.mkdir(parents=True, exist_ok=True)

    art = load_cbm_artifacts(ckpt_dir)
    K = art["centroids"].shape[0]
    scaler = art["scaler"]
    scaler_mean = torch.tensor(scaler.mean_, dtype=torch.float32)
    scaler_scale = torch.tensor(scaler.scale_, dtype=torch.float32)
    head_w = art["linear_head"].linear.weight.detach().cpu().float()  # (C, K)
    names = json.loads((ckpt_dir / cfg["names_file"]).read_text())["names"]

    clean = _load_clean_cache(ckpt_dir, cfg["clean_cache"])
    prop_root = Path(cfg["propagation_root"])
    ks = cfg["k_values"]

    # --- accumulators ---
    zero = lambda dt: torch.zeros(K, dtype=dt)  # noqa: E731
    shift = {  # per-family + global counts
        "global": {"count": zero(torch.long), "support": zero(torch.long)},
        "family": {},
    }
    full = {  # full-L2 metrics, summed over the dumped cells
        "retention": {k: {"count": zero(torch.long), "support": zero(torch.long)} for k in ks},
        "intrusion": {k: {"count": zero(torch.long), "support": zero(torch.long)} for k in ks},
        "rank_drift": zero(torch.float32),
        "rank_drift_abs": zero(torch.float32),
        "phi_drift": zero(torch.float32),
        "n": 0,
        "cells": [],
    }

    for corr in cfg["corruptions"]:
        fam = shift["family"].setdefault(
            corr, {"count": zero(torch.long), "support": zero(torch.long)}
        )
        for sev in cfg["severities"]:
            pdir = prop_root / f"{corr}_s{sev}" / "per_image"
            try:
                dump = load_per_image_cell(pdir, corr, sev)
            except FileNotFoundError:
                print(f"  [skip] missing cell {corr}_s{sev}")
                continue

            # Pass A — top-1 shift (always available).
            s = top1_shift_per_concept(
                dump["clean_top1_concept"], dump["corrupt_top1_concept"], K
            )
            for acc in (fam, shift["global"]):
                acc["count"] += s["shift_count"]
                acc["support"] += s["support"]

            # Pass B — full L2 metrics, only where dumped.
            if "concept_acts" not in dump:
                continue
            cell_ids = list(dump["image_ids"])
            clean_acts = _align_clean(clean, cell_ids)
            corrupt_acts = dump["concept_acts"].float()
            if not torch.equal(clean_acts.argmax(-1), dump["clean_top1_concept"]):
                raise RuntimeError(
                    f"clean-cache misalignment for {corr}_s{sev}: "
                    "aligned argmax != dumped clean_top1_concept"
                )

            for k in ks:
                r = retention_per_concept(clean_acts, corrupt_acts, k=k)
                full["retention"][k]["count"] += r["retained_count"]
                full["retention"][k]["support"] += r["support"]
                it = intrusion_per_concept(
                    clean_acts, corrupt_acts, k=k, bottom_k=cfg["bottom_k"]
                )
                full["intrusion"][k]["count"] += it["intruded_count"]
                full["intrusion"][k]["support"] += it["support"]

            rd = rank_drift_per_concept(clean_acts, corrupt_acts)
            phi = contribution_drift_per_concept(
                clean_acts, corrupt_acts, dump["clean_pred"],
                scaler_mean, scaler_scale, head_w,
            )
            n = rd["n"]
            full["rank_drift"] += rd["rank_drift"] * n
            full["rank_drift_abs"] += rd["rank_drift_abs"] * n
            full["phi_drift"] += phi["phi_drift"] * n
            full["n"] += n
            full["cells"].append(f"{corr}_s{sev}")
            print(f"  [full] {corr}_s{sev}  (N={n})")
            del clean_acts, corrupt_acts, dump

    return _write_outputs(cfg, out_dir, K, names, shift, full)


def _write_outputs(cfg, out_dir, K, names, shift, full) -> dict:
    report_n, min_sup = cfg["report_n"], cfg["min_support"]
    ks = cfg["k_values"]
    g = shift["global"]
    shift_rate = ratio(g["count"], g["support"])
    fam_rate = {
        f: ratio(v["count"], v["support"]) for f, v in shift["family"].items()
    }
    nf = max(full["n"], 1)
    ret = {k: ratio(full["retention"][k]["count"], full["retention"][k]["support"]) for k in ks}
    intr = {k: ratio(full["intrusion"][k]["count"], full["intrusion"][k]["support"]) for k in ks}
    rank_drift = full["rank_drift"] / nf
    rank_drift_abs = full["rank_drift_abs"] / nf
    phi_drift = full["phi_drift"] / nf

    def fnum(x):
        x = float(x)
        return None if x != x else round(x, 6)  # NaN -> null

    def mean_eligible(rate, support, thresh=min_sup):
        vals = rate[(support >= thresh) & ~torch.isnan(rate)]
        return fnum(vals.mean()) if vals.numel() else None

    def nanmean(rate):
        vals = rate[~torch.isnan(rate)]
        return fnum(vals.mean()) if vals.numel() else None

    records = []
    for k in range(K):
        rec = {
            "concept_id": k,
            "name": names[k] if k < len(names) else None,
            "shift_rate": fnum(shift_rate[k]),
            "shift_support": int(g["support"][k]),
        }
        if full["n"]:
            for kk in ks:
                rec[f"retention@{kk}"] = fnum(ret[kk][k])
                rec[f"intrusion@{kk}"] = fnum(intr[kk][k])
            rec["rank_drift"] = fnum(rank_drift[k])
            rec["rank_drift_abs"] = fnum(rank_drift_abs[k])
            rec["phi_drift"] = fnum(phi_drift[k])
        records.append(rec)

    # Rankings (full-coverage shift): most robust = lowest shift, support-gated.
    elig = [r for r in records if r["shift_support"] >= min_sup and r["shift_rate"] is not None]
    by_shift = sorted(elig, key=lambda r: r["shift_rate"])
    rank_view = {
        "metric": "shift_rate",
        "min_support": min_sup,
        "n_eligible": len(elig),
        "most_robust": by_shift[:report_n],
        "least_robust": by_shift[-report_n:][::-1],
    }
    per_family = {
        f: {
            "most_robust": [
                {"concept_id": i, "name": names[i], "shift_rate": fnum(fr[i]),
                 "shift_support": int(shift["family"][f]["support"][i])}
                for i in fr.argsort().tolist()
                if int(shift["family"][f]["support"][i]) >= min_sup
            ][:report_n],
        }
        for f, fr in fam_rate.items()
    }

    payload = {
        "dataset": cfg["dataset"],
        "num_concepts": K,
        "min_support": min_sup,
        "report_n": report_n,
        "k_values": ks,
        "phi_ref": cfg["phi_ref"],
        "coverage": {
            "shift": f"{len(cfg['corruptions'])} families × severities "
                     f"{cfg['severities']} (argmax)",
            "retention/intrusion/rank_drift/phi_drift":
                f"{len(full['cells'])} full-L2 cells: {full['cells']}",
        },
        "headline": {
            "mean_shift_eligible": mean_eligible(shift_rate, g["support"]),
            **({f"mean_retention@{k}": nanmean(ret[k]) for k in ks} if full["n"] else {}),
            **({f"mean_intrusion@{k}": nanmean(intr[k]) for k in ks} if full["n"] else {}),
            **({"mean_phi_drift": nanmean(phi_drift)} if full["n"] else {}),
        },
        "per_family_shift_mean": {
            f: mean_eligible(fam_rate[f], shift["family"][f]["support"])
            for f in fam_rate
        },
        "global_shift_ranking": rank_view,
        "per_family_shift": per_family,
        "concepts": records,
    }
    (out_dir / "leaderboard.json").write_text(json.dumps(payload, indent=2))

    cov = pd.DataFrame({
        "concept_id": [r["concept_id"] for r in records],
        "name": [r["name"] for r in records],
        "shift_support": [r["shift_support"] for r in records],
        **({f"retention@{ks[0]}_support":
            full["retention"][ks[0]]["support"].tolist()} if full["n"] else {}),
        **({f"intrusion@{ks[0]}_support":
            full["intrusion"][ks[0]]["support"].tolist()} if full["n"] else {}),
    })
    cov.to_csv(out_dir / "coverage.csv", index=False)

    summary = {
        "dataset": cfg["dataset"],
        "num_concepts": K,
        "n_full_cells": len(full["cells"]),
        "full_cells": full["cells"],
        "n_eligible_shift": len(elig),
        "leaderboard_path": str(out_dir / "leaderboard.json"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    print(f"Per-concept robustness leaderboard — {cfg['dataset']}")
    s = run(cfg)
    for k, v in s.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

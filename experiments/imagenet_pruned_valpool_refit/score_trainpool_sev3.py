#!/usr/bin/env python
"""Selection metric (a) for the reg-strength sweep: accuracy on the sev-3 corrupted TRAIN pool.

Version 1, 2026-10-30. Pool = the seeded corrupted-train cells of the xfamily recovery config
(cache.train_cell_root, sev 3, ten corruptions, 50 images/class = 50k per corruption, ids/labels
from train_clip_emb/imagenet/subset.pt). It is drawn from the ImageNet train split, so it is
disjoint from the 128k val pool every head is fit on and from the 50k test set (checked here).
Every finished head of the sweep (mults 0.1/0.3/3/10 and the reused deployed-strength cells,
arms full / dk<K_sub> / rand<K_sub>) is scored; the mean over the ten corruptions is metric (a).
Metric (b), clean accuracy on the 10 % val-pool hold slice, is read from the run records.

Appends reg_sweep_trainpool.jsonl (skip-if-scored, restartable).
    python score_trainpool_sev3.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(REPO / "src"))
from datasets.paths import CHECKPOINT_DIR, DATA_DIR  # noqa: E402
from cbm.dcbm.persistence import LinearProbe, load_cbm_artifacts  # noqa: E402

OUT_F = HERE / "reg_sweep_trainpool.jsonl"
MULTS = ("0.1", "0.3", "1", "3", "10")
ARMS = {"dcbm": ["full", "dk400", "rand400"], "lfcbm": ["full", "dk800", "rand800"],
        "pcbm_mmL": ["full", "dk800", "rand800"]}
SEEDS = (0, 1, 2)
SEV = 3
CORR = ["fog", "gaussian_noise", "motion_blur", "patch_masking", "salt_and_pepper",
        "jpeg_compression", "row_column_dropout", "random_pixel_dropout",
        "sparse_random_occlusion", "structured_pixel_dropout"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sfx(m: str) -> str:
    return "" if m == "1" else f"_lam{m}"


def load_pool():
    xcfg = yaml.safe_load((REPO / "src/cbm/families.yaml").read_text())
    sub = torch.load(REPO / xcfg["cache"]["train_z_root"] / "imagenet" / "subset.pt", map_location="cpu")
    root = Path(xcfg["cache"]["train_cell_root"].format(ds="imagenet"))
    cells = {}
    for c in CORR:
        d = torch.load(root / f"{c}_sev{SEV}.pt", map_location="cpu")
        ids = list(d.get("ids", d.get("image_ids")))
        assert ids == list(sub["ids"]), f"{c}: train-cell ids differ from subset.pt order"
        cells[c] = d["clip_emb"].float()
    y = torch.as_tensor(sub["y"]).long()
    from cbm.lfcbm import core
    vids = set(core.load_emb_split("imagenet", "val")[0])
    tids = set(core.load_emb_split("imagenet", "test")[0])
    assert not (vids | tids) & set(sub["ids"]), "selection pool overlaps the fit pool or test"
    return cells, y


def dcbm_heads():
    for m in MULTS:
        for arm in ARMS["dcbm"]:
            for s in SEEDS:
                f = HERE / f"dcbm{sfx(m)}" / "runs" / f"{arm}_seed{s}.pt"
                if f.exists():
                    yield m, arm, s, f


def family_heads(fam):
    for m in MULTS:
        for arm in ARMS[fam]:
            for s in SEEDS:
                rec = HERE / f"family{sfx(m)}" / "runs" / fam / f"{arm}_seed{s}.json"
                head = (DATA_DIR / f"valpool_refit{sfx(m)}" / "pruned_family_retrain" / fam
                        / f"{arm}_seed{s}.head.pt")
                if rec.exists() and head.exists():
                    yield m, arm, s, rec, head


@torch.no_grad()
def main() -> None:
    done = set()
    if OUT_F.exists():
        done = {(r["model"], r["mult"], r["arm"], r["seed"])
                for r in map(json.loads, OUT_F.read_text().splitlines())}
    todo_d = [h for h in dcbm_heads() if ("dcbm", h[0], h[1], h[2]) not in done]
    todo_f = {fam: [h for h in family_heads(fam) if (fam, h[0], h[1], h[2]) not in done]
              for fam in ("lfcbm", "pcbm_mmL")}
    if not todo_d and not any(todo_f.values()):
        print("nothing to score")
        return
    cells, y = load_pool()
    yd = y.to(DEV)
    print(f"pool: {len(CORR)} x {len(y)} sev-{SEV} corrupted train images, device {DEV}", flush=True)

    def emit(row):
        with OUT_F.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{row['model']} x{row['mult']} {row['arm']} s{row['seed']}: "
              f"train-sev3 {row['trainpool_sev3']:.4f} hold-clean {row['hold_clean']:.4f}", flush=True)

    # ---- DCBM: acts = softmax_K(z C^T / |C|^2) over the kept rows, per-head scaler + probe
    if todo_d:
        C = load_cbm_artifacts(CHECKPOINT_DIR / "imagenet_baseline")["centroids"].float()
        recs = [(m, arm, s, torch.load(f, map_location="cpu", weights_only=False))
                for m, arm, s, f in todo_d]
        groups = {}
        for r in recs:
            groups.setdefault(tuple(np.asarray(r[3]["keep_ids"]).tolist()), []).append(r)
        for keep, rs in groups.items():
            bank = C[torch.as_tensor(keep)].to(DEV)
            heads = []
            for m, arm, s, rec in rs:
                h = LinearProbe(bank.shape[0], rec["head_state"]["linear.weight"].shape[0])
                h.load_state_dict(rec["head_state"]); h.to(DEV).eval()
                sc = rec["scaler"]
                mu = torch.as_tensor(sc.mean_, dtype=torch.float32, device=DEV)
                sd = torch.as_tensor(sc.scale_, dtype=torch.float32, device=DEV)
                heads.append((m, arm, s, rec, h, mu, sd, {}))
            for c in CORR:
                z = cells[c].to(DEV)
                a = torch.softmax((z @ bank.t()) / (bank ** 2).sum(1), dim=1)
                for m, arm, s, rec, h, mu, sd, acc in heads:
                    acc[c] = float((h((a - mu) / sd).argmax(1) == yd).float().mean())
            for m, arm, s, rec, h, mu, sd, acc in heads:
                emit({"model": "dcbm", "mult": m, "arm": arm, "seed": s,
                      "trainpool_sev3": float(np.mean(list(acc.values()))), "per_corr": acc,
                      "hold_clean": float(rec["clean_val"])})

    # ---- LF-CBM / PCBM-mmL: deployed concept layer sliced to the kept columns, SAGA head
    spec = importlib.util.spec_from_file_location(
        "retrain_family", REPO / "experiments/imagenet_pruned_concepts_family_retrain/run.py")
    fm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fm)
    for fam, todo in todo_f.items():
        if not todo:
            continue
        core = fm._core(fam)
        art_full = core.load_artifacts(REPO / "experiments" / fm.FAMILY[fam]["exp"]
                                       / fm.FAMILY[fam]["model"], device=DEV)
        groups = {}
        for m, arm, s, recf, headf in todo:
            rec = json.loads(recf.read_text())
            hd = torch.load(headf, map_location="cpu")
            assert list(np.asarray(hd["keep"]).tolist()) == rec["keep_ids"]
            groups.setdefault(tuple(rec["keep_ids"]), []).append(
                (m, arm, s, rec, hd["W"].to(DEV).float(), hd["b"].to(DEV).float(), {}))
        for keep, hs in groups.items():
            art = fm.sliced_art(art_full, torch.as_tensor(keep, dtype=torch.long, device=DEV))
            for c in CORR:
                a = core.std_acts_from_emb(cells[c].to(DEV), art)
                for m, arm, s, rec, W, b, acc in hs:
                    acc[c] = float(((a @ W.t() + b).argmax(1) == yd).float().mean())
            for m, arm, s, rec, W, b, acc in hs:
                emit({"model": fam, "mult": m, "arm": arm, "seed": s,
                      "trainpool_sev3": float(np.mean(list(acc.values()))), "per_corr": acc,
                      "hold_clean": float(rec["val_acc"])})


if __name__ == "__main__":
    main()

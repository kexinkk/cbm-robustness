#!/usr/bin/env python
"""GT-anchored explanation loss + chance-normalized prediction loss, clean vs corrupted (added 2026-11-11).

Definitions in config.yaml.

Per (dataset, deployed model), full test split, predicted-class explanation:
    E(x)    top-k of phi^yhat = w_yhat * a~ (run_explanation_detail.explain; binary heads: margin row)
    S       1/k sum_e max_{g in G(x)} cos(t(e), t(g)), CLIP ViT-B/16 text, L2-normalized
    S_rand  mean S over n_rand random k-sets of the model's concept set (seeded; per class on CUB,
            per image on the skin sets); exact expectation (mean_k M) recorded as a check
    S_hat   (S - S_rand) / (1 - S_rand)
Prediction: A = top-1 (CUB, ImageNet) or AUROC of the margin logit (skin);
    F_acc = (A_cl - A_co) / (A_cl - A_chance), raw drop, old F (clean-correct flip rate),
    rescued share (clean-wrong -> corrupted-right, share of the test split).

    python run_gt_explanation.py --dataset cub --family dcbm
    python run_gt_explanation.py --dataset imagenet --family cfm --rescue-only
    python run_gt_explanation.py --dataset cub --family pcbm --positive-evidence

--positive-evidence (added 2026-11-11): E(x) = top-k of phi^yhat restricted to concepts with
positive standardized activation a~_k > 0; fewer than k qualify -> the qualifying ones (S and precision averaged
over |E|; |E| = 0 -> image undefined in that cell, NaN-excluded and counted). Output positive_evidence/<ds>/<fam>.json.

Output: <dataset>/<family>.json. Restartable (skip unless --force). CPU.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
import yaml
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "concept_topk_stability"),
                str(REPO / "experiments" / "cub_failure_analysis")]

from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from cbm.families import Family  # noqa: E402
from datasets.paths import DATA_DIR  # noqa: E402
from run import git_sha  # noqa: E402  (concept_topk_stability/run.py)
from run import topk_stable  # noqa: E402
from run_explanation_detail import explain, head_weights  # noqa: E402

CFM_NAMES = Path("data/checkpoints/cfm/SAE/concept_names.txt")
TEXT_CACHE = REPO / "data" / "gt_explanation_loss" / "text_emb"


# --- GT vocabulary -------------------------------------------------------------------

def cub_attr_text(a: str) -> str:
    """Koh attribute -> readable phrase ("has_wing_color::blue" -> "blue wing")."""
    grp, val = a.split("::")
    part = grp.removeprefix("has_")
    v = val.replace("_", " ")
    if part.endswith("_color"):
        p = part.removesuffix("_color").replace("_", " ")
        return f"{v} bird" if p == "primary" else f"{v} {p}"
    if part.endswith("_pattern"):
        p = part.removesuffix("_pattern").replace("_", " ")
        return f"{p} with eyebrow" if v == "eyebrow" else f"{v.replace('-', ' ')} {p}"
    if part == "bill_shape":
        return f"{v.replace('-', ' ')} bill"
    if part == "bill_length":
        return "bill shorter than head" if v == "shorter than head" else "bill about the same length as head"
    if part in ("tail_shape", "wing_shape"):
        return v.replace("-", " ")
    if part == "size":
        return re.sub(r"\s*\(.*\)", "", v) + " bird"
    if part == "shape":
        return f"{v} bird"
    raise ValueError(a)


def gt_vocab(ds: str):
    """(GT concept keys, GT texts, labels(ids, y_family) -> bool [N, G], unit_keys(ids) -> per-unit key)."""
    if ds == "cub":
        from run_concept_auc import label_tables
        _keep, names, labels = label_tables()
        attrs = json.loads((DATA_DIR / "checkpoints" / "slcbm" / "cub_processed" / "attributes.json")
                           .read_text())["attributes"]
        assert attrs == names, "Koh-112 order mismatch"
        texts = [cub_attr_text(a) for a in names]
        (HERE / "attribute_text_map.json").write_text(json.dumps(dict(zip(names, texts)), indent=1))

        def lab(ids):
            return labels(ids)[0].astype(bool)

        def units(ids):                 # class-level labels: one unit per class (name stem of the file)
            return [i.rsplit("_", 2)[0] for i in ids]
        return names, texts, lab, units
    from run_concept_auc_skin import label_fn
    names, labels = label_fn(ds)
    stem = {"skincon": "skincon_allconcepts", "derm7pt": "derm7pt"}[ds]
    bank = json.loads((DATA_DIR / "checkpoints" / "slcbm" / f"{stem}_processed" / "attributes.json")
                      .read_text())["bank_texts"]
    # SkinCon: dataset names verbatim. Derm7pt: dataset names are abbreviations (BWV, RegularDG, ...), so the
    # dataset's own column/value text (SL-CBM bank_texts: "blue whitish veil", ...) is used.
    texts = list(names) if ds == "skincon" else list(bank)

    def lab(ids):
        return labels(ids)[0].astype(bool)
    return names, texts, lab, (lambda ids: list(ids))


def model_names(ds: str, fam: str, F: Family, gt_names: list[str], gt_texts: list[str]):
    """(texts [K], source string, gt_index [K] or None for exact-match families)."""
    K = int(F.art["W_g"].shape[1])
    if fam in ("pcbm", "slcbm"):
        if fam == "pcbm":
            got = [str(c) for c in F.art["concepts"] if c]
        else:
            stem = F.feat_ds
            a = json.loads((DATA_DIR / "checkpoints" / "slcbm" / f"{stem}_processed" / "attributes.json").read_text())
            got = list(a.get("concepts") or a["attributes"])
        assert got == list(gt_names) and len(got) == K, f"{fam} concept order != GT order"
        return list(gt_texts), f"{fam}: GT vocabulary (index-identical to the GT concepts)", list(range(K))
    if fam == "dcbm":
        p = F.model_dir / "concept_names_vocab.json"
        d = json.loads(p.read_text())
        assert len(d["names"]) == K
        return d["names"], f"dcbm: {p} (CLIP-Dissect 20k vocab, nearest text to centroid, naming prompt " \
                           f"{d.get('prompt')!r})", None
    if fam == "lfcbm":
        n = [str(c) for c in F.art["concepts"]]
        assert len(n) == K
        return n, f"lfcbm: {F.model_dir} artifacts['concepts'] (LF-CBM filtered GPT concept list)", None
    if fam == "salfcbm":
        p = F.model_dir / "concepts.txt"
        n = [c for c in p.read_text().split("\n") if c.strip()]
        assert len(n) == K, (len(n), K)
        return n, f"salfcbm: {p}", None
    if fam == "cfm":
        n = CFM_NAMES.read_text().split("\n")[:K]
        assert len(n) == K and all(s.strip() for s in n)
        return n, f"cfm: {CFM_NAMES} (released SAE concept names, first {K})", None
    raise ValueError(fam)


def embed_texts(texts: list[str], template: str, key: str) -> torch.Tensor:
    TEXT_CACHE.mkdir(parents=True, exist_ok=True)
    p = TEXT_CACHE / f"{key}.pt"
    if p.exists():
        d = torch.load(p)
        if d["texts"] == texts and d["template"] == template:
            return d["emb"]
    import clip
    model, _ = clip.load("ViT-B/16", device="cpu", jit=False)
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(texts), 256):
            tok = clip.tokenize([template.format(t) for t in texts[s:s + 256]], truncate=True)
            out.append(model.encode_text(tok).float())
    emb = Fn.normalize(torch.cat(out), dim=-1)
    torch.save({"texts": texts, "template": template, "emb": emb}, p)
    return emb


# --- scoring -------------------------------------------------------------------------

def best_match(cos: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """M [U, K] = max_{g in G_u} cos[k, g] for each GT row G [U, Gn] (bool, non-empty)."""
    out = []
    for s in range(0, len(G), 64):
        m = G[s:s + 64].unsqueeze(1)                                   # [b, 1, Gn]
        c = cos.unsqueeze(0).expand(m.shape[0], -1, -1)                # [b, K, Gn]
        out.append(c.masked_fill(~m, -2.0).max(-1).values)
    return torch.cat(out)


def rand_floor(M: torch.Tensor, k: int, n_rand: int, seed: int) -> torch.Tensor:
    """S_rand per unit: mean S over n_rand uniform k-subsets (without replacement) of the K concepts."""
    g = torch.Generator().manual_seed(seed)
    out = torch.empty(len(M))
    for u in range(len(M)):
        idx = torch.rand(n_rand, M.shape[1], generator=g).topk(k, dim=1).indices
        out[u] = M[u][idx].mean()
    return out


def explain_pos(F: Family, W: torch.Tensor, x: torch.Tensor, cls: torch.Tensor, k: int, bs: int = 2048):
    """(top-k idx [N,k], valid [N,k]): top-k of phi^cls among concepts with a~_k > 0 (invalid slots -> index 0)."""
    tops, vals = [], []
    for s in range(0, len(x), bs):
        a = F.core.std_acts_from_emb(x[s:s + bs].to(F.device).float(), F.art).float().cpu()
        pos = a > 0
        phi = (W[cls[s:s + bs]] * a).masked_fill(~pos, float("-inf"))
        t = topk_stable(phi, k)
        v = pos.gather(1, t)
        tops.append(torch.where(v, t, torch.zeros_like(t)))
        vals.append(v)
    return torch.cat(tops), torch.cat(vals)


def predict(F: Family, x: torch.Tensor):
    with torch.no_grad():
        lg = torch.cat([F.logits(x[s:s + 4096]).float().cpu() for s in range(0, len(x), 4096)])
    return lg.argmax(1), lg


def acc_metric(ds: str, y: torch.Tensor, pred: torch.Tensor, lg: torch.Tensor) -> float:
    if ds in ("skincon", "derm7pt"):
        return float(roc_auc_score(y.numpy(), (lg[:, 1] - lg[:, 0]).numpy()))
    return float((pred == y).float().mean())


def boot_ci(v: np.ndarray, n: int, seed: int):
    rng = np.random.default_rng(seed)
    m = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def mean_cells(cells: dict, names: list[str]) -> dict:
    """Mean over corruptions of every scalar key; group split pooled (counts summed, deltas count-weighted)."""
    out = {}
    for key, v0 in cells[names[0]].items():
        if isinstance(v0, (int, float)) and not isinstance(v0, bool):
            vals = [cells[c][key] for c in names if cells[c][key] is not None]
            out[key] = float(np.mean(vals)) if vals else None
        elif key == "groups":
            grp = {}
            for gname in v0:
                n = sum(cells[c]["groups"][gname]["n"] for c in names)
                d = sum(cells[c]["groups"][gname]["n"] * (cells[c]["groups"][gname]["delta_mean"] or 0) for c in names)
                ctr = float(np.mean([cells[c]["groups"][gname]["contribution"] for c in names]))
                grp[gname] = {"n": n, "delta_mean": d / n if n else None, "contribution": ctr}
            out[key] = grp
        elif key == "photo":
            out[key] = mean_cells({c: cells[c]["photo"] for c in names}, names)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--rescue-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="only the first N cells, output to --out (smoke test)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--positive-evidence", action="store_true", help="E restricted to a~_k > 0")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    ds, fam = args.dataset, args.family
    PE = args.positive_evidence
    out = Path(args.out) if args.out else (HERE / "positive_evidence" if PE else HERE) / ds / f"{fam}.json"
    if out.exists() and not args.force:
        print(f"[skip] {out} exists"); return
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    F = Family(ds, fam, device="cpu")
    chance = cfg["chance"][ds]
    ids, x, y = F.clean("test")
    pred_cl, lg_cl = predict(F, x)
    A_cl = acc_metric(ds, y, pred_cl, lg_cl)
    ok_cl = pred_cl == y
    row = {i: n for n, i in enumerate(ids)}
    summ = {"dataset": ds, "family": fam, "model_dir": str(F.model_dir), "n_test": len(ids),
            "metric": "AUROC (margin logit)" if ds in ("skincon", "derm7pt") else "top-1",
            "A_clean": A_cl, "clean_top1": float(ok_cl.float().mean()), "chance": chance,
            "git_sha": git_sha(), "seeds": {"rand": cfg["seed_rand"], "boot": cfg["seed_boot"]}}

    expl = not args.rescue_only
    if expl:
        k = int(cfg.get("topk_override", {}).get(ds) or F.topk or cfg["topk"])
        W = head_weights(F)
        K = int(W.shape[1])
        gnames, gtexts, lab, units = gt_vocab(ds)
        mtexts, src, gidx = model_names(ds, fam, F, gnames, gtexts)
        G = torch.from_numpy(lab(ids))
        has_g = G.any(1)
        n_empty = int((~has_g).sum())
        ukeys = units(ids)
        uniq = sorted(set(ukeys[n] for n in range(len(ids)) if has_g[n]))
        upos = {u: j for j, u in enumerate(uniq)}
        first = {}
        for n, u in enumerate(ukeys):
            if has_g[n]:
                first.setdefault(u, n)
        Gu = G[[first[u] for u in uniq]]
        if ds == "cub":   # class-level: every image of a class shares G
            for n, u in enumerate(ukeys):
                assert torch.equal(G[n], Gu[upos[u]])
        uidx = torch.tensor([upos[ukeys[n]] if has_g[n] else -1 for n in range(len(ids))])
        tmpl = {}
        for tname, t in cfg["text_templates"].items():
            tg = embed_texts(gtexts, t, f"{ds}_gt_{tname}")
            tm = embed_texts(mtexts, t, f"{ds}_{fam}_{tname}")
            Mu = best_match(tm @ tg.t(), Gu)                                # [U, K]
            Sr_u = rand_floor(Mu, k, cfg["n_rand"], cfg["seed_rand"])
            tmpl[tname] = {"Mu": Mu, "Sr_u": Sr_u, "Sr_exact_u": Mu.mean(1)}
        with torch.no_grad():
            if PE:
                E_cl, V_cl = explain_pos(F, W, x, pred_cl, k)
            else:
                [(E_cl, _, _)] = explain(F, W, x, [pred_cl], k)
                V_cl = None
        pop = has_g.nonzero().squeeze(1)

        def score(E, rows, tname, V=None):
            """S, S_rand, S_hat for test rows `rows` (population indices into the clean order).
            V (positive evidence): valid slots; S = mean over valid slots, NaN when none is valid."""
            T = tmpl[tname]
            u = uidx[rows]
            Mg = T["Mu"][u.unsqueeze(1), E]
            S = Mg.mean(1) if V is None else (Mg * V).sum(1) / V.sum(1)
            Sr = T["Sr_u"][u]
            return S, Sr, (S - Sr) / (1 - Sr).clamp_min(1e-6)

        Vp_cl = V_cl[pop] if PE else None
        S_cl, Sr, Sh_cl = score(E_cl[pop], pop, "plain", Vp_cl)
        _, _, Sh_cl_ph = score(E_cl[pop], pop, "photo", Vp_cl)
        lo, hi = boot_ci(Sh_cl[~Sh_cl.isnan()].numpy(), cfg["n_boot"], cfg["seed_boot"])
        lo_ph, hi_ph = boot_ci(Sh_cl_ph[~Sh_cl_ph.isnan()].numpy(), cfg["n_boot"], cfg["seed_boot"])

        def precision(E, V):
            hit = G[pop].gather(1, E).float()
            return hit.mean(1) if V is None else (hit * V).sum(1) / V.sum(1)
        prec_cl = precision(E_cl[pop], Vp_cl) if gidx is not None else None
        if PE:
            nv = Vp_cl.sum(1)
            summ["positive_evidence"] = {
                "rule": "top-k of phi^yhat among concepts with a~_k > 0; |E| < k -> the qualifying ones",
                "clean_share_lt_k": float((nv < k).float().mean()), "clean_n_empty_E": int((nv == 0).sum()),
                "clean_mean_E": float(nv.float().mean()),
                "clean_share_positive_concepts": None}
            if gidx is not None:   # random rates: E|G|/K and over the positive pool E[|G and P| / |P|] (clean)
                with torch.no_grad():
                    a_all = torch.cat([F.core.std_acts_from_emb(x[b:b + 2048].float(), F.art).float().cpu()
                                       for b in range(0, len(x), 2048)])[pop]
                P = a_all > 0
                summ["positive_evidence"]["clean_share_positive_concepts"] = float(P.float().mean())
                summ["positive_evidence"]["random_rate_K"] = float(G[pop].float().mean())
                summ["positive_evidence"]["random_rate_positive_pool"] = float(
                    ((G[pop] & P).sum(1).float() / P.sum(1).clamp_min(1)).mean())
        summ.update({
            "K": K, "topk": k, "name_source": src, "gt_texts": dict(zip(gnames, gtexts)),
            "n_empty_G": n_empty, "n_expl": int(len(pop)), "n_units": len(uniq),
            "floor_unit": "class" if ds == "cub" else "image",
            "clean": {"S": float(S_cl.nanmean()), "S_rand": float(Sr.mean()),
                      "S_rand_exact": float(tmpl["plain"]["Sr_exact_u"][uidx[pop]].mean()),
                      "S_hat": float(Sh_cl.nanmean()), "n_denom_lt_0.01": int(((1 - Sr) < 0.01).sum()),
                      "exact_precision": float(prec_cl.nanmean()) if prec_cl is not None else None,
                      "photo": {"S_hat": float(Sh_cl_ph.nanmean())}},
            "clean_gate": {"S_hat_mean": float(Sh_cl.nanmean()), "ci95": [lo, hi], "pass": lo > 0,
                           "photo": {"S_hat_mean": float(Sh_cl_ph.nanmean()), "ci95": [lo_ph, hi_ph], "pass": lo_ph > 0}},
        })
        ok_pop = ok_cl[pop]

    cells = {}
    grid = [(c, s) for c in resolve_corruptions(cfg["corruption_set"]) for s in cfg["severities"]]
    for c, s in grid[:args.smoke or None]:
        cids, xc = F.test_cell(c, s)
        assert len(set(cids)) == len(cids)
        keep = [n for n, i in enumerate(cids) if i in row]
        idx = torch.tensor([row[cids[n]] for n in keep])
        if ds != "imagenet":
            assert len(idx) == len(ids), f"{c}_s{s}: {len(idx)} != {len(ids)}"
        xc = xc[keep]
        pred_co, lg_co = predict(F, xc)
        yy = y[idx]
        okc, oko = ok_cl[idx], pred_co == yy
        A_co = acc_metric(ds, yy, pred_co, lg_co)
        A_cl_sub = A_cl if len(idx) == len(ids) else acc_metric(ds, yy, pred_cl[idx], lg_cl[idx])
        r = {"n_test": len(idx), "A_clean": A_cl_sub, "A_corr": A_co, "raw_drop": A_cl_sub - A_co,
             "F_acc": (A_cl_sub - A_co) / (A_cl_sub - chance),
             "old_F": float((~oko[okc]).float().mean()) if okc.any() else None,
             "rescued_share": float((~okc & oko).float().mean()),
             "corr_top1": float(oko.float().mean())}
        if expl:
            # population rows (clean order) -> position in this cell
            pos = torch.empty(len(ids), dtype=torch.long)
            pos[idx] = torch.arange(len(idx))
            pc = pos[pop]
            with torch.no_grad():
                if PE:
                    E_co, V_co = explain_pos(F, W, xc[pc], pred_co[pc], k)
                else:
                    [(E_co, _, _)] = explain(F, W, xc[pc], [pred_co[pc]], k)
                    V_co = None
            S_co, _, Sh_co = score(E_co, pop, "plain", V_co)
            _, _, Sh_co_ph = score(E_co, pop, "photo", V_co)
            d = Sh_cl - Sh_co
            dv = ~d.isnan()
            oc = oko[pc]
            groups = {}
            for gname, m in {"cl_correct_co_correct": ok_pop & oc, "cl_correct_co_wrong": ok_pop & ~oc,
                             "cl_wrong_co_correct": ~ok_pop & oc, "cl_wrong_co_wrong": ~ok_pop & ~oc}.items():
                m = m & dv
                groups[gname] = {"n": int(m.sum()), "delta_mean": float(d[m].mean()) if m.any() else None,
                                 "contribution": float(d[m].sum() / dv.sum())}
            r.update({"n": int(len(pop)), "S_clean": float(S_cl.nanmean()), "S_corr": float(S_co.nanmean()),
                      "S_rand": float(Sr.mean()), "S_hat_clean": float(Sh_cl.nanmean()),
                      "S_hat_corr": float(Sh_co.nanmean()), "L_E": float(d.nanmean()),
                      "L_E_rel": float(d.nanmean() / Sh_cl.nanmean()),
                      "share_improved": float((Sh_co[dv] > Sh_cl[dv]).float().mean()),
                      "share_equal": float((Sh_co[dv] == Sh_cl[dv]).float().mean()),
                      "groups": groups,
                      "photo": {"S_hat_clean": float(Sh_cl_ph.nanmean()), "S_hat_corr": float(Sh_co_ph.nanmean()),
                                "L_E": float((Sh_cl_ph - Sh_co_ph).nanmean())}})
            if PE:
                r["share_lt_k_corr"] = float((V_co.sum(1) < k).float().mean())
                r["n_empty_E_corr"] = int((V_co.sum(1) == 0).sum())
                r["n_undefined_delta"] = int((~dv).sum())
            if gidx is not None:
                r["exact_precision_clean"] = float(prec_cl.nanmean())
                r["exact_precision_corr"] = float(precision(E_co, V_co).nanmean())
        cells[f"{c}_s{s}"] = r
        print(f"[{ds}/{fam}] {c}_s{s} A {A_cl_sub:.3f}->{A_co:.3f} F_acc={r['F_acc']:.3f} "
              f"rescued={r['rescued_share']:.3f}" +
              (f" Shat {r['S_hat_clean']:.3f}->{r['S_hat_corr']:.3f} L_E={r['L_E']:.3f}" if expl else "") +
              f" ({time.time()-t0:.0f}s)", flush=True)
    summ["per_severity"] = {f"sev{s}": mean_cells(cells, [c for c in cells if c.endswith(f"_s{s}")])
                            for s in cfg["severities"] if any(c.endswith(f"_s{s}") for c in cells)}
    summ["cells"] = cells
    out.write_text(json.dumps(summ, indent=1))
    print(f"[done] {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

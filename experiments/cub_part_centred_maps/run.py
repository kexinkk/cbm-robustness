#!/usr/bin/env python
"""Part-centred average concept maps, CUB (added 2026-10-30). CPU.

Reads only (never writes) experiments/concept_localization/cub/{gt.pt,<fam>/maps/*.pt} and the v1 part labels
experiments/cub_concept_localization/<fam>/concept_parts.json (the pairs of compute_metrics.pointing_appendix:
every label except object / none, '+'-joined labels included via cub_parts.group_part_indices).

Pairs: (image, slot) of the clean top-5-by-contribution concepts (fixed across conditions) whose concept carries
a part label and with >= 1 visible keypoint of that part group inside the 224 frame. Per pair: the 14x14 (SALF 7x7)
concept map -> bilinear 224 -> relu -> / per-map max; a 64x64 window centred on each visible group keypoint
(NaN outside the image), averaged over the group keypoints (one weight per pair), then nan-mean over pairs.
Conditions: clean, sev 3, sev 5 (sev cells pooled over the 10 corruptions, same pairs).
Centre-peak ratio = mean of the central 16x16 / mean of the 64x64 window of the averaged crop (1 = flat;
> 1 = peaks at the keypoint). Bars: the dataset prior map (mean GT mask) and the centred Gaussian (sigma 56 px)
through the same crops of the same pairs.

    python experiments/cub_part_centred_maps/run.py
Writes part_centred.pt (averaged windows), part_centred_summary.{json,md}, part_centred_maps.pdf.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from corruptions.corruption_eval import resolve_corruptions  # noqa: E402
from datasets.cub_parts import group_part_indices  # noqa: E402

LOC = REPO / "experiments" / "concept_localization" / "cub"
PARTS_DIR = REPO / "experiments" / "cub_concept_localization"
FAMS = ["dcbm", "lfcbm", "pcbm", "cfm", "salfcbm", "slcbm"]
FAM_LABEL = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM", "cfm": "CFM", "salfcbm": "SALF-CBM", "slcbm": "SL-CBM"}
MAP_LABEL = {"dcbm": "LeGrad", "lfcbm": "LeGrad", "pcbm": "LeGrad", "cfm": "native", "salfcbm": "native", "slcbm": "native"}
PART_GROUP = {"beak": "head", "crown": "head", "forehead": "head", "left eye": "head", "right eye": "head", "nape": "head",
              "throat": "head", "left wing": "wing", "right wing": "wing", "tail": "tail", "left leg": "leg",
              "right leg": "leg", "back": "body", "belly": "body", "breast": "body"}   # = cub_concept_localization/examples.py
W, H2, C = 64, 32, 16          # window, half window, central box
CONDS = ["clean", "sev3", "sev5"]


def pos_norm(u: torch.Tensor) -> torch.Tensor:
    u = u.clamp_min(0)
    return u / u.flatten(-2).max(-1).values.clamp_min(1e-12)[..., None, None]


def up(m: torch.Tensor) -> torch.Tensor:
    return Fn.interpolate(m.float()[:, None], size=(224, 224), mode="bilinear", align_corners=False)[:, 0]


def centre_map() -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(224.), torch.arange(224.), indexing="ij")
    return torch.exp(-((xx - 112) ** 2 + (yy - 112) ** 2) / (2 * 56. ** 2))


def build_pairs(fam: str, concepts: torch.Tensor, gt: dict) -> list[tuple[int, int, list[tuple[int, int]]]]:
    lab = json.loads((PARTS_DIR / fam / "concept_parts.json").read_text())["concepts"]
    kp, vis = gt["keypoints"], gt["visible"]
    pairs = []
    for i in range(concepts.shape[0]):
        for j in range(concepts.shape[1]):
            g = lab[f"concept_{int(concepts[i, j])}"]["label"]
            if g in ("object", "none"):
                continue
            pts = []
            for p in group_part_indices(g, PART_GROUP):
                x, yv = float(kp[i, p, 0]), float(kp[i, p, 1])
                if bool(vis[i, p]) and 0 <= x < 224 and 0 <= yv < 224:
                    pts.append((int(round(yv)), int(round(x))))
            if pts:
                pairs.append((i, j, pts))
    return pairs


def crops(maps224: torch.Tensor, pts_list: list[list[tuple[int, int]]]) -> torch.Tensor:
    """maps224 [P,224,224] (one per pair) -> [P,64,64] keypoint-centred windows, nan-mean over the pair's keypoints."""
    pad = Fn.pad(maps224, (H2, H2, H2, H2), value=float("nan"))
    out = torch.empty(len(pts_list), W, W)
    for k, pts in enumerate(pts_list):
        out[k] = torch.stack([pad[k, r:r + W, c:c + W] for r, c in pts]).nanmean(0)   # padded coords: r-32+32
    return out


def ratio(win: torch.Tensor) -> float:
    a = H2 - C // 2
    return float(win[a:a + C, a:a + C].nanmean() / win.nanmean())


def cond_files(cond: str) -> list[str]:
    return ["clean"] if cond == "clean" else [f"{c}_s{cond[-1]}" for c in resolve_corruptions("combined")]


def family_windows(fam: str, gt: dict) -> dict:
    clean = torch.load(LOC / fam / "maps" / "clean.pt")
    assert list(clean["ids"]) == list(gt["ids"])
    pairs = build_pairs(fam, clean["concepts"], gt)
    rows = torch.tensor([p[0] for p in pairs]); slots = torch.tensor([p[1] for p in pairs]); pts = [p[2] for p in pairs]
    res = {"n_pairs": len(pairs), "n_images": int(rows.unique().numel())}
    for cond in CONDS:
        acc = []
        for f in cond_files(cond):
            d = clean if f == "clean" else torch.load(LOC / fam / "maps" / f"{f}.pt")
            assert torch.equal(d["concepts"], clean["concepts"])
            m = d["maps"][rows, slots]
            for s in range(0, len(m), 1000):
                acc.append(crops(pos_norm(up(m[s:s + 1000])), pts[s:s + 1000]))
        res[cond] = torch.cat(acc).nanmean(0)
    n = len(pairs)
    res["prior"] = crops(pos_norm(gt["prior"].float())[None].expand(n, 224, 224).contiguous(), pts).nanmean(0)
    res["centre"] = crops(centre_map()[None].expand(n, 224, 224).contiguous(), pts).nanmean(0)
    return res


def thesis_rc() -> dict:
    base = {"axes.grid": False, "font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 9,
            "ytick.labelsize": 9, "legend.fontsize": 8, "figure.dpi": 120}
    try:
        with mpl.rc_context({"text.usetex": True, "font.family": "serif", "text.latex.preamble": r"\usepackage{lmodern}"}):
            f = mpl.figure.Figure(); f.text(0.5, 0.5, "x"); f.savefig(Path("/dev/null"), format="pdf")
        return {**base, "text.usetex": True, "font.family": "serif", "text.latex.preamble": r"\usepackage{lmodern}"}
    except Exception:
        return {**base, "text.usetex": False, "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                "mathtext.fontset": "stix"}


def figure(win: dict, summ: dict) -> None:
    cols = CONDS + ["prior", "centre"]
    title = {"clean": "clean", "sev3": "sev 3", "sev5": "sev 5", "prior": "prior map", "centre": "centre Gaussian"}
    vmax = max(float(np.nanmax(win[f][c].numpy())) for f in FAMS for c in cols)
    with mpl.rc_context(thesis_rc()):
        fig, axs = plt.subplots(len(FAMS), len(cols), figsize=(6.0, 7.4), gridspec_kw={"wspace": 0.06, "hspace": 0.12})
        for r, f in enumerate(FAMS):
            for c, cond in enumerate(cols):
                ax = axs[r, c]
                im = ax.imshow(win[f][cond].numpy(), cmap="viridis", vmin=0, vmax=vmax, extent=(-H2, H2, H2, -H2))
                ax.add_patch(mpl.patches.Rectangle((-C / 2, -C / 2), C, C, fill=False, ec="white", lw=0.6, ls="--"))
                ax.text(-H2 + 3, H2 - 4, f"{summ[f][cond]:.2f}", color="white", fontsize=8, va="bottom")
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if r == 0:
                    ax.set_title(title[cond], fontsize=10)
                if c == 0:
                    ax.set_ylabel(f"{FAM_LABEL[f]}\n({MAP_LABEL[f]})", fontsize=9)
        cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
        cb.set_label("mean normalized map value", fontsize=9); cb.ax.tick_params(labelsize=8)
        fig.savefig(HERE / "part_centred_maps.pdf", bbox_inches="tight", pad_inches=0.02)
        fig.savefig(HERE / "part_centred_maps.png", bbox_inches="tight", pad_inches=0.02, dpi=110)
        plt.close(fig)


def main() -> None:
    gt = torch.load(LOC / "gt.pt")
    gt.setdefault("prior", gt["obj_mask"].float().mean(0))
    cache = HERE / "part_centred.pt"
    win = torch.load(cache) if cache.exists() else {}
    for f in FAMS:
        if f in win:
            print(f"[skip] {f}", flush=True); continue
        win[f] = family_windows(f, gt)
        torch.save(win, cache)
        print(f"[{f}] pairs={win[f]['n_pairs']} " + " ".join(f"{c}={ratio(win[f][c]):.3f}" for c in CONDS + ["prior", "centre"]), flush=True)
    summ = {f: {c: ratio(win[f][c]) for c in CONDS + ["prior", "centre"]} | {"n_pairs": win[f]["n_pairs"], "n_images": win[f]["n_images"]} for f in FAMS}
    summ_out = {"families": summ, "window_px": W, "central_px": C, "conds": "sev = mean over 10 corruptions",
                "git_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    (HERE / "part_centred_summary.json").write_text(json.dumps(summ_out, indent=1))
    L = ["# CUB part-centred average maps (F2, E15 2026-10-30)", "",
         "Centre-peak ratio = mean of the central 16×16 / mean of the 64×64 keypoint-centred window of the pair-averaged",
         "concept map (relu, per-map max-normalized, bilinear 224). 1 = flat around the part; > 1 = peaks at the keypoint.",
         "Pairs = clean top-5-by-contribution concepts with a v1 part label and ≥1 visible keypoint of that group (same pairs",
         "in every condition); sev 3 / sev 5 pooled over the 10 corruptions. Bars: prior map and centre Gaussian (σ = 56 px)",
         "through the same crops.", "",
         "| family | map | pairs (images) | clean | sev 3 | sev 5 | prior bar | centre bar |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for f in FAMS:
        s = summ[f]
        L.append(f"| {FAM_LABEL[f]} | {MAP_LABEL[f]} | {s['n_pairs']} ({s['n_images']}) | {s['clean']:.3f} | {s['sev3']:.3f} | "
                 f"{s['sev5']:.3f} | {s['prior']:.3f} | {s['centre']:.3f} |")
    L += ["", "Figure: `part_centred_maps.pdf` (rows = families, columns = clean / sev 3 / sev 5 / prior / centre; shared colour scale;",
          "dashed box = central 16×16; number = centre-peak ratio)."]
    (HERE / "part_centred_summary.md").write_text("\n".join(L) + "\n")
    figure(win, summ)
    print((HERE / "part_centred_summary.md").read_text())


if __name__ == "__main__":
    main()

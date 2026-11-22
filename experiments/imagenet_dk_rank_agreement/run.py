"""Cross-corruption rank agreement of d_k (ImageNet; DCBM, LF-CBM, PCBM-mmL).

Version 2026-10-25. Closes the poster todo "be more precise" on the dk_overview caption:
how similar is the concept ranking by d_k across corruption types and severities?

For each family, from dk_grid (K, 10 corruptions, 5 severities):
  d_k^f      = mean over severities of corruption f
  d_k^{-f}   = mean over severities and the 9 other corruptions (leave-one-out, no self-overlap)
  d_k        = all-corruption, all-severity mean (the reported d_k)
Metrics per corruption f:
  spearman_vs_all   = rho(d_k^f, d_k)       (inflated: d_k contains f)
  spearman_vs_loo   = rho(d_k^f, d_k^{-f})  (headline: no shared data)
  top_overlap_loo   = |low-20% of d_k^f  &  low-20% of d_k^{-f}| / |low-20%|
Plus per severity s: rho(d_k^s over all corruptions, d_k), and the mean pairwise rho over the 45 corruption pairs.

Run: sbatch scripts/slurm/dk_rank_agreement/run.sbatch
"""
import itertools
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())


def rho(a, b):
    return float(spearmanr(a, b).correlation)


def low_set(x, n):
    return set(np.argsort(x)[:n].tolist())


def analyse(grid_path, table_path, top_frac):
    z = np.load(REPO / grid_path, allow_pickle=True)
    G = z["dk_grid"]                                   # (K, F, S)
    fams = [str(f) for f in z["families"]]
    sevs = [int(s) for s in z["severities"]]
    dk = pd.read_csv(REPO / table_path).d_k.values
    assert np.abs(G.mean(axis=(1, 2)) - dk).max() < 1e-6, "d_k table != grid mean"
    K, F, _ = G.shape
    n_top = int(round(top_frac * K))
    per_f = G.mean(axis=2)                             # (K, F)

    per_corruption = {}
    for fi, f in enumerate(fams):
        loo = np.delete(per_f, fi, axis=1).mean(axis=1)
        per_corruption[f] = {
            "spearman_vs_all": rho(per_f[:, fi], dk),
            "spearman_vs_loo": rho(per_f[:, fi], loo),
            "top_overlap_loo": len(low_set(per_f[:, fi], n_top) & low_set(loo, n_top)) / n_top,
        }
    pairwise = [rho(per_f[:, i], per_f[:, j]) for i, j in itertools.combinations(range(F), 2)]
    per_severity = {s: rho(G[:, :, si].mean(axis=1), dk) for si, s in enumerate(sevs)}

    def agg(key):
        v = np.array([d[key] for d in per_corruption.values()])
        return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
                "argmin": fams[int(v.argmin())]}

    return {"K": int(K), "n_top": n_top,
            "spearman_vs_all": agg("spearman_vs_all"),
            "spearman_vs_loo": agg("spearman_vs_loo"),
            "top_overlap_loo": agg("top_overlap_loo"),
            "pairwise_spearman": {"mean": float(np.mean(pairwise)), "min": float(np.min(pairwise)),
                                  "max": float(np.max(pairwise))},
            "per_severity_spearman_vs_all": per_severity,
            "per_corruption": per_corruption}


def main():
    out = REPO / CFG["out_dir"]
    res = {name: analyse(p["grid"], p["table"], CFG["top_frac"]) for name, p in CFG["families"].items()}
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    summary = {"git_sha": sha, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               "top_frac": CFG["top_frac"], "results": res}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for name, r in res.items():
        print(f"{name:7s} K={r['K']:5d}  rho(f, loo) mean {r['spearman_vs_loo']['mean']:.3f} "
              f"min {r['spearman_vs_loo']['min']:.3f} ({r['spearman_vs_loo']['argmin']})  "
              f"rho(f, all) mean {r['spearman_vs_all']['mean']:.3f}  "
              f"pairwise mean {r['pairwise_spearman']['mean']:.3f} min {r['pairwise_spearman']['min']:.3f}  "
              f"low-20% overlap(loo) mean {r['top_overlap_loo']['mean']:.2f}  "
              f"per-sev rho {[round(v, 3) for v in r['per_severity_spearman_vs_all'].values()]}")
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()

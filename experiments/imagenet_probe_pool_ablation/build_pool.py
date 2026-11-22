#!/usr/bin/env python
"""Extra fit ids + stage-tar member list for the probe-pool ablation (added 2026-10-24).

    python build_pool.py members <members.txt>

Writes experiments/imagenet_probe_pool_ablation/extra_ids.txt ("<id>\t<rank>", rank = position
within its class, 0..n_extra-1; pool 100 = rank < 50, pool 200 = rank < 150) and verify_ids.txt
(first `verify_per_class` ids per class of the 50 pool, re-embedded per cell as a pixel check).
Members = both lists in the imagenet.tar layout imagenet/train_full/<wnid>/<id>; the tar itself
is copied by experiments/cfm_features/stage_tar.py copy (one streamed pass of imagenet.tar).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from cbm.dcbm.core import load_emb_split  # noqa: E402
from cbm.families import Family  # noqa: E402

EXTRA = HERE / "extra_ids.txt"
VERIFY = HERE / "verify_ids.txt"


def main() -> None:
    assert sys.argv[1] == "members", sys.argv
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    ids, _, y, _ = load_emb_split("imagenet", "train")
    fit_ids, y_fit = Family("imagenet", cfg["family"]).fit_subset()
    fit = set(fit_ids)
    assert fit <= set(ids), "50/class pool not inside the DCBM train split"
    rng = np.random.default_rng(cfg["extra_seed"])
    extra, verify = [], []
    for c in range(int(y.max()) + 1):
        cand = sorted(ids[k] for k in (y == c).nonzero(as_tuple=True)[0].tolist() if ids[k] not in fit)
        pick = rng.permutation(len(cand))[:cfg["n_extra"]]
        assert len(pick) == cfg["n_extra"], (c, len(cand))
        extra += [(cand[j], r) for r, j in enumerate(pick)]
        verify += [i for i, yy in zip(fit_ids, y_fit.tolist()) if yy == c][:cfg["verify_per_class"]]
    EXTRA.write_text("".join(f"{i}\t{r}\n" for i, r in extra))
    VERIFY.write_text("".join(f"{i}\n" for i in verify))
    names = [i for i, _ in extra] + verify
    Path(sys.argv[2]).write_text("".join(f"imagenet/train_full/{i.split('_')[0]}/{i}\n" for i in names))
    print(f"extra {len(extra)} + verify {len(verify)} members -> {sys.argv[2]}")


if __name__ == "__main__":
    main()

"""Write the DCBM concept-subset file for Derm7pt / SkinCon (gotcha #3: before SAM2).

Subset = ALL train images (Derm7pt 413, SkinCon 2,326), named `<tok>_rand_all.txt`
so it does not imply a per-class cap (cf. CUB_rand_30 = full CUB train). Reads only
the split manifest (no image bytes), so it is login-node safe.

    python scripts/data_prep/skin_dcbm_build_subsets.py --dataset derm7pt
"""

from __future__ import annotations

import argparse
from collections import Counter

from cbm.dcbm import skin


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(skin.DATASETS))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    rows = skin.read_manifest(a.dataset, "train")
    out = skin.subset_file(a.dataset)
    if out.exists() and not a.overwrite:
        print(f"[skip] {out} exists")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = sorted(r["image_id"] for r in rows)
    assert len(ids) == len(set(ids))
    out.write_text("\n".join(ids) + "\n")
    print(f"[write] {out}  n={len(ids)}  per-class={dict(Counter(r['label'] for r in rows))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

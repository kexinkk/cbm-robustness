"""DCBM concept names + centroid crops for the RQ2 figures (added 2026-10-24).

DCBM centroids are unnamed. Per deployed bank (C.meta(ds)["model_dir"]["dcbm"]) this caches
  concept_names_vocab.json   open-vocab name per centroid (DCBM §3.4: nearest CLIP text embedding over
                             the CLIP-Dissect 20k vocabulary, prompt "a photo of a {}"; = ImageNet bank's)
  centroid_crops.json        nearest SAM2 training crop per centroid (cosine in CLIP space)
  centroid_crops/c<k>.jpg    that crop, copied out of the loose crops/ tree or the crops tar shards
Display-only metadata: no map or metric changes. Skip-if-exists per file.

  sbatch scripts/slurm/cpu_task.sbatch python experiments/concept_localization/prep_dcbm_concepts.py
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE)]
import exp_common as C  # noqa: E402
from cbm.dcbm.concept_names import load_centroid_representative_crops  # noqa: E402
from cbm.dcbm.concept_naming import name_centroids_from_vocab  # noqa: E402


def materialize_crops(crops: dict[int, Path], out: Path) -> None:
    out.mkdir(exist_ok=True)
    todo = {k: p for k, p in crops.items() if not (out / f"c{k}.jpg").exists()}
    for k, p in list(todo.items()):
        if p.exists():
            shutil.copyfile(p, out / f"c{k}.jpg"); todo.pop(k)
    if not todo:
        return
    # crops/ not on disk: one sequential pass over each tar shard (<seg_dir>_crops*.tar next to <seg_dir>/)
    seg_root = next(iter(todo.values())).parents[2]           # .../Segments/<seg_dir>/crops/<cls>/<fn>
    want = {f"{seg_root.name}/{p.relative_to(seg_root)}": k for k, p in todo.items()}
    for shard in sorted(seg_root.parent.glob(f"{seg_root.name}_crops*.tar")):
        with tarfile.open(shard) as tf:
            for m in tf:
                k = want.pop(m.name, None)
                if k is not None:
                    (out / f"c{k}.jpg").write_bytes(tf.extractfile(m).read())
        if not want:
            break
    if want:
        raise FileNotFoundError(f"{len(want)} crops not found, e.g. {next(iter(want))}")


def main(datasets: list[str]) -> None:
    for ds in datasets:
        md = Path(C.meta(ds)["model_dir"]["dcbm"])
        names = name_centroids_from_vocab(ds, baseline_name=md.name)["names"]
        crops = load_centroid_representative_crops(ds, baseline_name=md.name)
        materialize_crops(crops, md / "centroid_crops")
        print(f"[ok] {ds} ({md.name}): {len(names)} names, e.g. {names[:6]}; crops -> {md / 'centroid_crops'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cub", "imagenet", "skincon", "derm7pt"])
    main(ap.parse_args().datasets)

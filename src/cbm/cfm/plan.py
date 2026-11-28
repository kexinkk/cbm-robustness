"""Work plan + shard protocol shared by the two halves of the CFM feature pass.

Imported from BOTH envs (project env producer, the CFM env consumer), so stdlib +
numpy + yaml only — never torch-dependent code or other project modules.

Unit = "unit name" = one output file: ``clean_<split>`` -> ``<out>/<ds>/clean_<split>.pt``,
``<corr>_s<sev>`` -> ``<out>/<ds>/cells/<corr>_s<sev>.pt``, ``train_<corr>_sev3`` ->
``<out>/<ds>/train_cells/<corr>_sev3.pt``, ``train_clean_subset`` -> ``train_cells/clean_subset.pt``.
A config item is ``clean_<split>``, a corruption name (expands to its 5 severities), or
``train:<corr>`` / ``train:clean_subset`` (corrupted-train fit pool, sev 3), or
``train:<corr>@<sev>`` for another severity (added 2026-10-03).

Shards (producer -> consumer, on $TMPDIR): ``<px>/<unit>/shard_<k>.npy`` (uint8 NHWC) +
``shard_<k>.json`` ({"ids", "classes"}); the json is renamed into place last, so its
presence means the shard is complete. ``DONE.json`` closes a unit; ``FAILED`` aborts.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

HENDRYCKS = ("motion_blur", "gaussian_noise", "jpeg_compression", "fog")
SENSOR = ("random_pixel_dropout", "salt_and_pepper", "sparse_random_occlusion",
          "patch_masking", "row_column_dropout", "structured_pixel_dropout")
# == corruption_eval.resolve_corruptions("combined") (asserted in make_pixels.py)
COMBINED = HENDRYCKS + SENSOR


def load_cfg(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if os.environ.get("CFM_FEATURES_OUT"):   # smoke runs: redirect outputs off the real tree
        cfg["out_root"] = os.environ["CFM_FEATURES_OUT"]
    return cfg


def units_for_task(cfg: dict, dataset: str, task: int) -> list[str]:
    items = cfg["datasets"][dataset]["tasks"][task]
    out = []
    for it in items:
        if it.startswith("clean_"):
            out.append(it)
        elif it.startswith("train:"):          # corrupted-TRAIN fit pools (sev 3 default)
            name = it[len("train:"):]
            sev = 3
            if "@" in name:                     # train:<corr>@<sev> (other severities, 2026-10-03)
                name, sev = name.split("@")
                sev = int(sev)
            out.append("train_clean_subset" if name == "clean_subset" else f"train_{name}_sev{sev}")
        else:
            assert it in COMBINED, it
            out.extend(f"{it}_s{s}" for s in cfg["severities"])
    return out


def all_units(cfg: dict, dataset: str) -> list[str]:
    return [u for t in range(len(cfg["datasets"][dataset]["tasks"]))
            for u in units_for_task(cfg, dataset, t)]


def parse_unit(unit: str) -> tuple[str, str | None, int | None]:
    """-> ("clean", split, None) | ("cell", corruption, severity)
          | ("train_clean", "subset", None) | ("train_cell", corruption, 3)"""
    if unit == "train_clean_subset":
        return "train_clean", "subset", None
    if unit.startswith("train_"):
        corr, sev = unit[len("train_"):].rsplit("_sev", 1)
        return "train_cell", corr, int(sev)
    if unit.startswith("clean_"):
        return "clean", unit[len("clean_"):], None
    corr, sev = unit.rsplit("_s", 1)
    return "cell", corr, int(sev)


def out_path(cfg: dict, dataset: str, unit: str) -> Path:
    root = Path(cfg["out_root"]) / dataset
    if unit.startswith("train_"):
        return root / "train_cells" / (unit[len("train_"):] + ".pt")
    return root / (f"{unit}.pt" if unit.startswith("clean_") else f"cells/{unit}.pt")


# ----------------------------------------------------------------------------- shards
def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


class ShardWriter:
    def __init__(self, px_root: Path, unit: str, max_pending: int):
        self.dir = Path(px_root) / unit
        self.dir.mkdir(parents=True, exist_ok=True)
        self.k = 0
        self.n = 0
        self.max_pending = max_pending

    def write(self, arr: np.ndarray, ids: list[str], classes: list[str]) -> None:
        assert arr.dtype == np.uint8 and arr.ndim == 4 and arr.shape[-1] == 3, (arr.dtype, arr.shape)
        assert len(ids) == len(arr) == len(classes)
        while len(list(self.dir.glob("shard_*.json"))) >= self.max_pending:
            time.sleep(0.5)
        stem = self.dir / f"shard_{self.k:05d}"
        np.save(str(stem) + ".tmp.npy", arr)
        os.replace(str(stem) + ".tmp.npy", str(stem) + ".npy")
        _atomic_json(Path(str(stem) + ".json"), {"ids": list(ids), "classes": list(classes)})
        self.k += 1
        self.n += len(ids)

    def close(self, meta: dict) -> None:
        _atomic_json(self.dir / "DONE.json", {"n": self.n, "n_shards": self.k, **meta})


def mark_failed(px_root: Path, msg: str) -> None:
    Path(px_root).mkdir(parents=True, exist_ok=True)
    (Path(px_root) / "FAILED").write_text(msg)


def iter_shards(px_root: Path, unit: str, *, poll: float = 0.5, stall_timeout: float = 1800.0):
    """Yield (arr, ids, classes) in shard order; returns DONE meta via StopIteration.value.
    Deletes each shard after it has been yielded (and the consumer came back)."""
    d = Path(px_root) / unit
    k, last = 0, time.time()
    while True:
        if (Path(px_root) / "FAILED").exists():
            raise RuntimeError(f"producer FAILED: {(Path(px_root) / 'FAILED').read_text()}")
        js = d / f"shard_{k:05d}.json"
        if js.exists():
            meta = json.loads(js.read_text())
            npy = d / f"shard_{k:05d}.npy"
            arr = np.load(npy)
            yield arr, meta["ids"], meta["classes"]
            npy.unlink()
            js.unlink()
            k, last = k + 1, time.time()
            continue
        done = d / "DONE.json"
        if done.exists():
            meta = json.loads(done.read_text())
            if meta["n_shards"] == k:
                return meta
        if time.time() - last > stall_timeout:
            raise TimeoutError(f"no shard {k} for {unit} in {stall_timeout}s")
        time.sleep(poll)

"""Behaviour-preserving check: CondaShim (proj=I, stock head) reproduces each
CBM's native deployed forward, bit-for-bit within float tolerance. CPU-only —
login-node safe (no training, no GPU).

    python experiments/tta_conda_robust/validate_shim.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from recovery.conda.shim import CondaShim  # noqa: E402

CFG = yaml.safe_load((HERE / "config.yaml").read_text())
torch.manual_seed(0)


def _check(name: str, a: torch.Tensor, b: torch.Tensor, atol: float = 1e-4) -> None:
    d = (a - b).abs().max().item()
    ok = torch.allclose(a, b, atol=atol, rtol=1e-3)
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}: max|Δ|={d:.2e}")
    if not ok:
        raise SystemExit(f"validation FAILED for {name}")


def check_dcbm() -> None:
    from cbm.dcbm.persistence import load_cbm_artifacts
    from datasets.paths import CHECKPOINT_DIR
    from cbm.dcbm.pipeline import propagate

    art = load_cbm_artifacts(CHECKPOINT_DIR / CFG["cbms"]["dcbm"]["bank_ckpt"], device="cpu")
    D = art["centroids"].shape[1]
    z = torch.randn(16, D)
    ref = propagate(z, art, device="cpu")["logits"]
    shim = CondaShim.from_dcbm(art, device="cpu").eval()
    with torch.no_grad():
        got, _, _ = shim(z)
    print(f"DCBM  K={shim.K} D={shim.D} C={shim.C}")
    _check("dcbm logits", got, ref)


def check_lfcbm() -> None:
    from cbm.lfcbm import core as lf
    mdir = REPO_ROOT / CFG["cbms"]["lfcbm"]["model"]
    art = lf.load_artifacts(mdir, device="cpu")
    D = art["W_c"].shape[1]
    z = torch.randn(16, D)
    ref = lf.logits_from_std(lf.std_acts_from_emb(z, art), art)
    shim = CondaShim.from_lfcbm(art, device="cpu").eval()
    with torch.no_grad():
        got, _, _ = shim(z)
    print(f"LFCBM K={shim.K} D={shim.D} C={shim.C}")
    _check("lfcbm logits", got, ref)


def check_pcbm() -> None:
    from cbm.pcbm import core as pc
    mdir = REPO_ROOT / CFG["cbms"]["pcbm_mmL"]["model"]
    art = pc.load_artifacts(mdir, device="cpu")
    D = art["cavs"].shape[1]
    z = torch.randn(16, D)
    ref = pc.logits_from_std(pc.std_acts_from_emb(z, art), art)
    shim = CondaShim.from_pcbm(art, device="cpu").eval()
    with torch.no_grad():
        got, _, _ = shim(z)
    print(f"PCBM  K={shim.K} D={shim.D} C={shim.C}")
    _check("pcbm logits", got, ref)


if __name__ == "__main__":
    check_dcbm()
    check_lfcbm()
    check_pcbm()
    print("\nAll three CondaShim forwards match native CBM forwards.")

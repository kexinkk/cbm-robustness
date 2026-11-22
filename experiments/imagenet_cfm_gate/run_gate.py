"""CFM reproduction gate: released ImageNet probe on our clean ImageNet test split.

Runs in the CFM fork env (the CFM env), not the project env. Drives the fork
unedited: builds CLIP-DINOiser via upstream hydra config + build_model (same as
cfm.utils.get_img_model, minus its hardcoded device="cuda" so the CPU smoke path
works), loads the SAE via dictionary_learning.load_dictionary, wraps both in
cfm.cfm.CFM, and applies the released Linear(8192, 1000, bias=False) probe.

Usage:
    python experiments/imagenet_cfm_gate/run_gate.py                     # full gate
    python experiments/imagenet_cfm_gate/run_gate.py --limit 256         # smoke
    python experiments/imagenet_cfm_gate/run_gate.py --load-only --device cpu   # login-node import/ckpt check

Writes experiments/imagenet_cfm_gate/{summary.json, preds.pt} (skip-if-exists unless --force).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
import yaml

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from datasets.paths import imagenet_dir  # noqa: E402  (stdlib-only module)


def _shim_cfm_backbone_pkg():
    """Work around upstream cfm/clip_dinoiser_backbone/__init__.py (commit 5fb7540).

    It does `from ...clip_dinoiser_backbone.maskclip import *` — three dots climb
    above the top-level `cfm` package -> ImportError on any `import cfm.utils`.
    Intended semantics are `from .maskclip import *; from .clip_dinoiser import *;
    from .builder import build_model`. We register the package module ourselves
    (same __path__, so the fork's source is used unedited) and replay that import
    order, which also resolves the builder <-> clip_dinoiser circular import.
    """
    import importlib
    import types
    import cfm
    name = "cfm.clip_dinoiser_backbone"
    if name in sys.modules:
        return
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(Path(cfm.__file__).parent / "clip_dinoiser_backbone")]
    pkg.__package__ = name
    sys.modules[name] = pkg
    cfm.clip_dinoiser_backbone = pkg
    for sub in ("maskclip", "clip_dinoiser", "builder"):
        mod = importlib.import_module(f"{name}.{sub}")
        for k, v in vars(mod).items():
            if not k.startswith("_"):
                setattr(pkg, k, v)


def build_cfm(cfg: dict, device: str):
    sys.path.insert(0, os.environ.get("CFM_REPO", cfg["cfm_repo"]))
    _shim_cfm_backbone_pkg()
    from hydra import compose
    import cfm.utils  # noqa: F401  (runs hydra initialize() on clip_dinoiser_backbone/configs)
    from cfm.clip_dinoiser_backbone.builder import build_model
    from cfm.cfm import CFM
    from dictionary_learning.utils import load_dictionary

    ckpt_dir = Path(cfg["ckpt_dir"])
    hcfg = compose(config_name=cfg["dinoiser_cfg"])
    fe = build_model(hcfg.model, ["dummy"])
    check = torch.load(ckpt_dir / cfg["dinoiser_ckpt"], map_location="cpu", weights_only=False)
    res = fe.load_state_dict(check["model_state_dict"], strict=False)
    # strict=False upstream: the frozen CLIP backbone is not in last.pt. Anything
    # missing OUTSIDE clip_backbone means the trained heads did not load.
    missing_heads = [k for k in res.missing_keys if not k.startswith("clip_backbone.")]
    load_info = {
        "n_ckpt_keys": len(check["model_state_dict"]),
        "n_missing_total": len(res.missing_keys),
        "missing_non_backbone": missing_heads,
        "unexpected": list(res.unexpected_keys),
    }
    if missing_heads:
        raise RuntimeError(f"CLIP-DINOiser heads not loaded: {missing_heads}")
    fe = fe.to(device).eval()

    ae, ae_cfg = load_dictionary(str(ckpt_dir / cfg["sae_dir"]), device)
    ae = ae.eval()
    model = CFM(feature_extractor=fe, autoencoder=ae, apply_found=False, device=device).eval()

    sd = torch.load(ckpt_dir / cfg["probe_ckpt"], map_location="cpu", weights_only=False)
    W = sd["model"]["weight"].float().to(device)  # [1000, 8192]
    assert W.shape == (1000, 8192), W.shape
    assert set(sd["model"].keys()) == {"weight"}, sd["model"].keys()
    return model, W, load_info


def preprocess():
    from torchvision import transforms
    # == cfm.utils.get_img_model preprocess for dinoclip_ViT-B/16 (no Normalize; MaskCLIP normalizes)
    return transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])


@torch.no_grad()
def concept_patch_acts(model, x):
    """[B, HW, 8192] SAE activations; same calls as CFM.get_aggregated_concept_activations(use_threshold=True)."""
    return concept_patch_acts_all(model, x)["threshold"]


@torch.no_grad()
def concept_patch_acts_all(model, x):
    """Both SAE encodings from one encoder pass:
    threshold — learned-threshold codes (CFM.get_aggregated_concept_activations default);
    dense     — post-ReLU pre-threshold acts, what upstream returns for use_threshold=False
                (the `..._max_no_threshold` probe configs in method_utils)."""
    pooled_v = model.feature_extractor.get_pooled_feats(x)
    flat = pooled_v.flatten(start_dim=2).permute(0, 2, 1)
    enc, _, dense = model.autoencoder.encode(flat, return_active=True, use_threshold=True)
    return {"threshold": enc, "dense": dense}


def pool(acts, how):
    if how == "max":
        return acts.max(dim=1)[0]
    if how == "mean":
        return acts.mean(dim=1)
    if how == "max_plus_mean":
        return acts.max(dim=1)[0] + acts.mean(dim=1)
    raise ValueError(how)


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(EXP_DIR / "config.yaml"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--load-only", action="store_true", help="build model + probe, no data pass")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    device = args.device or cfg["device"]
    limit = args.limit if args.limit is not None else cfg["limit"]
    torch.manual_seed(cfg["seed"])

    summary_path = EXP_DIR / ("summary.json" if limit is None else f"summary_limit{limit}.json")
    if summary_path.exists() and not args.force and not args.load_only:
        print(f"[skip] {summary_path} exists (use --force)")
        return

    t0 = time.time()
    model, W, load_info = build_cfm(cfg, device)
    print(f"[load] CFM + probe on {device} in {time.time() - t0:.1f}s; {json.dumps(load_info)}")
    if args.load_only:
        x = torch.rand(2, 3, 224, 224, device=device)
        acts = concept_patch_acts(model, x)
        ref = model.get_aggregated_concept_activations(x, construction_method="max", use_threshold=True)
        assert torch.allclose(pool(acts, "max"), ref), "pooling mismatch vs CFM.get_aggregated_concept_activations"
        print(f"[load-only] acts {tuple(acts.shape)}, active/patch={(acts > 0).sum(-1).float().mean():.2f}, "
              f"logits {tuple((pool(acts, 'max') @ W.t()).shape)} OK")
        return

    from torchvision.datasets import ImageFolder
    root = imagenet_dir() / cfg["split"]
    ds = ImageFolder(str(root), transform=preprocess())
    assert len(ds.classes) == 1000, len(ds.classes)
    assert ds.classes == sorted(ds.classes) and ds.classes[0] == "n01440764", ds.classes[:3]
    if limit is not None:
        ds = torch.utils.data.Subset(ds, list(range(min(limit, len(ds)))))
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                                     num_workers=cfg["num_workers"], pin_memory=True)
    print(f"[data] {root}: n={len(ds)}")

    # variant = "<encoding>/<pooling>"; the legacy primary name "max" = "threshold/max"
    encodings = cfg.get("encodings", ["threshold"])
    poolings = [f"{e}/{p}" for e in encodings for p in cfg["poolings"]]
    primary = cfg["primary_pooling"] if "/" in cfg["primary_pooling"] else f"threshold/{cfg['primary_pooling']}"
    preds = {p: [] for p in poolings}
    top5 = {p: 0 for p in poolings}
    labels, nact = [], []
    t1 = time.time()
    for i, (x, y) in enumerate(dl):
        x = x.to(device, non_blocking=True)
        acts_all = concept_patch_acts_all(model, x)
        acts = acts_all["threshold"]
        if i == 0:
            ref = model.get_aggregated_concept_activations(x, construction_method="max", use_threshold=True)
            assert torch.allclose(pool(acts, "max"), ref), "pooling mismatch vs CFM.get_aggregated_concept_activations"
        nact.append((acts > 0).sum(-1).float().mean().item())
        for p in poolings:
            enc, how = p.split("/")
            logits = pool(acts_all[enc], how) @ W.t()
            preds[p].append(logits.argmax(1).cpu())
            top5[p] += (logits.topk(5, dim=1).indices.cpu() == y[:, None]).any(1).sum().item()
        labels.append(y)
        if i % 50 == 0:
            done = sum(len(l) for l in labels)
            acc = {p: round((torch.cat(preds[p]) == torch.cat(labels)).float().mean().item(), 4)
                   for p in poolings if p.endswith("/max")}
            print(f"[{done}/{len(ds)}] running top1={acc} "
                  f"{done / (time.time() - t1):.0f} img/s", flush=True)
    labels = torch.cat(labels)
    n = len(labels)
    metrics = {}
    for p in poolings:
        pr = torch.cat(preds[p])
        metrics[p] = {"top1": (pr == labels).float().mean().item(), "top5": top5[p] / n}
    prim = metrics[primary]["top1"]
    g = cfg["gate"]
    passed = abs(prim - g["target_top1"]) <= g["tolerance"]

    torch.save({"labels": labels, **{f"pred_{p.replace('/', '_')}": torch.cat(preds[p]) for p in poolings}},
               EXP_DIR / "preds.pt")
    summary = {
        "experiment": "imagenet_cfm_gate",
        "split": cfg["split"], "n": n, "limit": limit,
        "primary_pooling": primary,
        "top1": prim, "metrics": metrics,
        "target_top1": g["target_top1"], "tolerance": g["tolerance"],
        "passed": bool(passed) if limit is None else None,
        "mean_active_concepts_per_patch": sum(nact) / len(nact),
        "load_info": load_info,
        "git_sha": git_sha(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "versions": {k: version(k) for k in ["torch", "torchvision", "open_clip_torch", "dictionary-learning", "numpy"]},
        "wall_s": time.time() - t0,
        "config": cfg,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ["n", "top1", "metrics", "passed", "wall_s"]}, indent=2))


if __name__ == "__main__":
    main()

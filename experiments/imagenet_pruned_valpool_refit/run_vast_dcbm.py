#!/usr/bin/env python
"""DCBM val-pool refit on the rented GPU instance (2026-11-24): the deployed recipe on the 128k ImageNet val pool, stratified
90 % fit / 10 % hold (valpool_split.split_indices, as run_dcbm.py), with run_vast.py's shim instead of the upstream CBM
class (whose instance copy lacks the label attributes run_dcbm.py patches). --config picks the strength
(config_dcbm.yaml = deployed lambda_1, config_dcbm_lam0.1.yaml = x0.1). Outputs <here>/<out>/runs/<arm>_seed<s>.pt and
<here>/<out>/eval_results.jsonl in run.py's record format; --phase eval scores them with run.py::run_eval."""
import argparse, importlib.util, sys, time
from pathlib import Path
import numpy as np, torch, yaml
from sklearn.preprocessing import StandardScaler
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / "experiments/imagenet_pruned_bank_deployed_retrain"))
from valpool_split import split_indices
spec = importlib.util.spec_from_file_location("dcbm_run_vast", REPO / "experiments/imagenet_pruned_bank_deployed_retrain/run_vast.py")
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V); R = V.R
from cbm.dcbm.bridge import evaluate_split
from cbm.lfcbm.core import load_emb_split
from loaders.paths import CHECKPOINT_DIR
from cbm.dcbm.persistence import load_cbm_artifacts

def run_train(cfg, out_dir, arm, seed):
    runs = out_dir / "runs"; runs.mkdir(parents=True, exist_ok=True); out = runs / f"{arm}_seed{seed}.pt"
    if out.exists(): print(f"skip: {out} exists"); return
    device = cfg["device"]; t0 = time.time()
    art = load_cbm_artifacts(CHECKPOINT_DIR / cfg["checkpoint"]); C = art["centroids"].float()
    bank_np, ids = R.resolve_bank(arm, seed, C, cfg["sev"]); bank = torch.as_tensor(bank_np)
    _, Xv, yv, classes = load_emb_split("imagenet", "val"); assert len(classes) == 1000
    fit, hold = split_indices(yv.numpy(), cfg["valpool"]["hold_frac"], cfg["valpool"]["split_seed"])
    Xtr, ytr, Xva, yva = Xv[torch.as_tensor(fit)], yv[torch.as_tensor(fit)], Xv[torch.as_tensor(hold)], yv[torch.as_tensor(hold)]
    cdir = CHECKPOINT_DIR / cfg["checkpoint"] / "clean_propagation"
    Xte = torch.load(cdir / "clip_emb.pt", map_location="cpu").float(); yte = torch.load(cdir / "labels.pt", map_location="cpu").long()
    print(f"val-pool refit: fit {len(fit)} / hold {len(hold)}; arm={arm} seed={seed} bank {tuple(bank.shape)} lambda_1={cfg['lambda_1']}", flush=True)
    cbm = V._Shim(); a_tr = V._acts(Xtr, bank, device); cbm.scaler = StandardScaler().fit(a_tr)
    cbm.X_train = cbm.scaler.transform(a_tr); del a_tr
    cbm.X_val = cbm.scaler.transform(V._acts(Xva, bank, device)); cbm.X_test = cbm.scaler.transform(V._acts(Xte, bank, device))
    eye = np.eye(1000, dtype=np.float64); cbm.y_train, cbm.y_val, cbm.y_test = eye[ytr.numpy()], eye[yva.numpy()], eye[yte.numpy()]
    t_pre = time.time()
    model = R._train_resumable(cbm, cfg, seed, runs / f"{arm}_seed{seed}.train_ckpt.pt", None); assert model is not None
    t_train = time.time()
    val = evaluate_split(cbm, cbm.X_val, cbm.y_val, device=device, batch_size=cfg["batch_size"], one_hot=cfg["one_hot"])
    test = evaluate_split(cbm, cbm.X_test, cbm.y_test, device=device, batch_size=cfg["batch_size"], one_hot=cfg["one_hot"])
    rec = {"arm": arm, "seed": seed, "keep_ids": np.asarray(ids, dtype=np.int64), "native_bank": None,
           "head_state": {k: v.cpu() for k, v in cbm.model.state_dict().items()}, "scaler": cbm.scaler,
           "clean_val": val["accuracy"], "clean_test": test["accuracy"],
           "config": {k: cfg[k] for k in ("epochs", "batch_size", "lambda_1", "lr", "checkpoint")},
           "context": {"runner": "run_vast_dcbm.py (val-pool refit)", "fit_n": int(len(fit)), "hold_n": int(len(hold)), **cfg["valpool"]},
           "timing_seconds": {"preprocess": t_pre - t0, "train": t_train - t_pre, "total": time.time() - t0}}
    torch.save(rec, out); (runs / f"{arm}_seed{seed}.train_ckpt.pt").unlink(missing_ok=True)
    print(f"done: {out}  clean_val={val['accuracy']:.4f}  clean_test={test['accuracy']:.4f} ({rec['timing_seconds']['train']:.0f}s train)", flush=True)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", default="config_dcbm.yaml"); p.add_argument("--out", default="dcbm_vast")
    p.add_argument("--phase", required=True, choices=["train", "eval"]); p.add_argument("--arm"); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(); cfg = yaml.safe_load((HERE / a.config).read_text()); out_dir = HERE / a.out
    if a.phase == "train": run_train(cfg, out_dir, a.arm, a.seed)
    else:
        R.RUNS_DIR, R.EVAL_F = out_dir / "runs", out_dir / "eval_results.jsonl"; R.run_eval(cfg)

if __name__ == "__main__":
    main()

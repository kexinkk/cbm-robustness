#!/usr/bin/env python
"""Consumer half of the CFM feature pass — runs in the CFM env (see config.yaml header).

Reads the unit list the producer (make_pixels.py) wrote to <px-root>/PLAN.json, consumes
its uint8 shards, runs CFM + LAION hook, and writes per unit
    <out_root>/<ds>/{clean_<split>.pt | cells/<corr>_s<sev>.pt}
    = {"image_ids", "classes", "cfm_max" [N,8192] fp16, "laion_z" [N,512] fp32, "meta"}
(atomic tmp->rename; skip-if-exists lives in the producer's plan).

Modes:
    --selftest                         model/hook checks on random input (GPU)
    --check-probe                      released ImageNet probe on imagenet/clean_test.pt
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from cbm.cfm.plan import iter_shards, load_cfg, out_path  # noqa: E402


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(HERE.parents[1]), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def check_probe(cfg: dict) -> None:
    """Check (ii): released probe on the stored clean ImageNet test cfm_max."""
    blob = torch.load(out_path(cfg, "imagenet", "clean_test"), map_location="cpu", weights_only=False)
    sd = torch.load(Path(cfg["cfm"]["ckpt_dir"]) / cfg["cfm"]["probe_ckpt"], map_location="cpu", weights_only=False)
    W = sd["model"]["weight"].float()
    wnids = sorted(set(blob["classes"]))
    assert len(wnids) == 1000
    y = torch.tensor([wnids.index(c) for c in blob["classes"]])
    pred = torch.cat([(blob["cfm_max"][s:s + 4096].float() @ W.t()).argmax(1)
                      for s in range(0, len(y), 4096)])
    top1 = (pred == y).float().mean().item()
    gate = json.loads((HERE.parent / "imagenet_cfm_gate" / "summary.json").read_text())
    gp = torch.load(HERE.parent / "imagenet_cfm_gate" / "preds.pt", map_location="cpu")
    res = {"n": len(y), "top1_from_stored_fp16": top1,
           "gate_top1": gate["metrics"]["dense/max"]["top1"], "abs_diff": abs(top1 - gate["metrics"]["dense/max"]["top1"]),
           "nonzero_per_image_mean": (blob["cfm_max"] > 0).sum(1).float().mean().item()}
    # per-image agreement with the gate (gate order = sorted ImageFolder)
    if "pred_dense_max" in gp:
        order = sorted(range(len(y)), key=lambda i: (blob["classes"][i], blob["image_ids"][i]))
        res["pred_agreement_with_gate"] = (pred[order] == gp["pred_dense_max"]).float().mean().item()
    out = Path(cfg["out_root"]) / "imagenet" / "verify" / "probe_check.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def encode_text(cfg: dict, ds: str) -> None:
    """LAION text head: same open_clip ViT-B-16 laion2b_s34b_b88k as the image side;
    prompts from <out>/<ds>/zs_prompts.json (zs_prompts.py). Per template: encode_text ->
    unit-norm; mean over templates -> renormalise (= pseudo_labels.encode_class_text)."""
    import open_clip
    spec = json.loads((Path(cfg["out_root"]) / ds / "zs_prompts.json").read_text())
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion2b_s34b_b88k")
    dev = "cuda" if torch.cuda.is_available() else "cpu"   # GPU: 80-template ImageNet ensemble ~2.8 h on CPU (2026-10-11)
    model = model.to(dev).eval()
    tok = open_clip.get_tokenizer("ViT-B-16")
    per = []
    with torch.no_grad():
        for tpl in spec["templates"]:
            f = model.encode_text(tok([tpl.format(n) for n in spec["names"]]).to(dev)).float().cpu()
            per.append(f / f.norm(dim=-1, keepdim=True))
    tf = torch.stack(per).mean(0)
    tf = tf / tf.norm(dim=-1, keepdim=True)
    out = Path(cfg["out_root"]) / ds / "laion_text.pt"
    torch.save({"classes": spec["classes"], "names": spec["names"], "templates": spec["templates"],
                "text_feats": tf, "model": "open_clip ViT-B-16 laion2b_s34b_b88k",
                "git_sha": git_sha()}, out)
    print(f"[text] {ds}: {tuple(tf.shape)} -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--dataset")
    ap.add_argument("--task", type=int)
    ap.add_argument("--px-root")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-probe", action="store_true")
    ap.add_argument("--text", nargs="+", help="datasets: write <ds>/laion_text.pt")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    if args.check_probe:
        return check_probe(cfg)
    if args.text:
        for ds in args.text:
            encode_text(cfg, ds)
        return

    from cbm.cfm.model import CFMLaion, to_tensor_batch
    torch.manual_seed(0)
    t0 = time.time()
    m = CFMLaion(cfg["cfm"], "cuda")
    print(f"[load] {time.time() - t0:.1f}s", flush=True)
    if args.selftest:
        print(json.dumps(m.selftest(torch.rand(4, 3, 224, 224, device="cuda")), indent=1))
        return

    px = Path(args.px_root)
    while not (px / "PLAN.json").exists():
        if (px / "FAILED").exists():
            raise RuntimeError((px / "FAILED").read_text())
        time.sleep(1)
    units = json.loads((px / "PLAN.json").read_text())
    print(f"[plan] {units}", flush=True)
    bs = cfg["cfm"]["batch_size"]
    for unit in units:
        t1 = time.time()
        ids, classes, cm, lz, ps, ms = [], [], [], [], [], []
        gen = iter_shards(px, unit)
        while True:
            try:
                arr, sid, scls = next(gen)
            except StopIteration as e:
                done = e.value
                break
            for s in range(0, len(arr), bs):
                x = to_tensor_batch(arr[s:s + bs]).to("cuda", non_blocking=True)
                c, z = m(x)
                if os.environ.get("STAGE_P"):
                    ps.append(m.last_p.cpu())
                if os.environ.get("STAGE_M"):
                    ms.append(m.last_m.half().cpu())
                cm.append(c.half().cpu())
                lz.append(z.cpu())
            ids += sid
            classes += scls
        cfm_max, laion_z = torch.cat(cm), torch.cat(lz)
        assert len(ids) == done["n"] == cfm_max.shape[0] == laion_z.shape[0]
        assert torch.isfinite(laion_z).all() and torch.isfinite(cfm_max.float()).all()
        dt = time.time() - t1
        meta = {"unit": unit, "dataset": args.dataset, "n": len(ids), "input_hw": done["shape"],
                "pixel_verify": done["verify"], "git_sha": git_sha(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                "cfm_max_nonzero_mean": (cfm_max > 0).sum(1).float().mean().item(),
                "wall_s": dt,
                "cfm_max": "dense post-ReLU SAE acts (encode()[2]), spatial max over 14x14",
                "laion_z": "open_clip ViT-B-16 laion2b_s34b_b88k encode_image, unnormalised"}
        op = out_path(cfg, args.dataset, unit)
        op.parent.mkdir(parents=True, exist_ok=True)
        tmp = op.with_suffix(".pt.tmp")
        blob = {"image_ids": ids, "classes": classes, "cfm_max": cfm_max, "laion_z": laion_z, "meta": meta}
        if os.environ.get("STAGE_P"):   # local-family decomposition: stage input only (own out_root)
            blob = {"image_ids": ids, "classes": classes, "p": torch.cat(ps), "laion_z": laion_z, "meta": meta,
                    "p_def": "spatial mean over 14x14 of the DINOiser-pooled LAION features the SAE encodes, 512-d"}
        if os.environ.get("STAGE_M"):   # local-family pm split: mean-pooled SAE codes (own out_root)
            blob = {"image_ids": ids, "classes": classes, "m": torch.cat(ms), "laion_z": laion_z, "meta": meta,
                    "m_def": "token mean over 14x14 of the dense SAE codes (cfm_max = their max), 8192-d fp16"}
        torch.save(blob, tmp)
        os.replace(tmp, op)
        print(f"[unit] {unit}: n={len(ids)} {len(ids) / dt:.0f} img/s nnz={meta['cfm_max_nonzero_mean']:.0f} "
              f"-> {op}", flush=True)


if __name__ == "__main__":
    main()

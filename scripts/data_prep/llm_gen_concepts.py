#!/usr/bin/env python
"""LF-CBM-style concept generation with open-weight LLMs (Derm7pt / SkinCon).

Faithful to Label-free CBM's recipe (third_party/Label-free-CBM/GPT_initial_concepts.ipynb):
three few-shot prompt types per class ("important" features, things "around",
"superclass"), temperature 0.7, 2 samples per class and prompt type, union of the
outputs. Three minimal domain adaptations (author call 2026-09-30):
  * prompt subjects = the dataset's fine diagnoses, not only the 2 task classes;
  * few-shot examples are dermatology conditions OUTSIDE the dataset's label set
    (LF-CBM used goldfish / beer glass), phrased for the imaging modality;
  * "around" = surrounding skin / body-site context, since a lesion has no
    "things commonly seen around it" in the object sense.
Two LLMs (open weights, Apache-2.0), union + dedup downstream
(scripts/data_prep/llm_filter_concepts.py). Backends:
  * vllm (default): local offline vLLM on the cluster, Qwen/Qwen3.8-27B-FP8 and
    openai/gpt-oss-120b (MXFP4) from the workspace HF cache, HF_HUB_OFFLINE=1.
    All prompts batched in one llm.chat; per prompt SamplingParams(n=2, seed=0).
    Reasoning off: Qwen enable_thinking=False; gpt-oss reasoning_effort=low
    (harmony), only the final-channel text is kept.
  * hf_router: HF Inference Providers (router.huggingface.co, provider pinned),
    HF_TOKEN from the env, never logged. Hosted partial run archived in
    experiments/derm7pt_concepts/_archive_hosted_partial/.

Outputs (experiments/<ds>_concepts/):
    raw/<model_slug>/<ptype>.json   {subject: [response_text, ...]}
    provenance.json                 models, provider, served model id, prompts,
                                    sampling params, timestamps, usage
Resumable: subjects already present in a raw file are skipped.

    sbatch ... scripts/slurm/llm/gen_concepts.sbatch derm7pt qwen3.8-27b   # vllm
    python scripts/data_prep/llm_gen_concepts.py --backend hf_router --dataset derm7pt
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import json
import os
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[2]
WS = Path("data")
ROUTER = "https://router.huggingface.co/v1/chat/completions"
MODELS = {"qwen3.8-27b": "Qwen/Qwen3.8-27B", "gpt-oss-120b": "openai/gpt-oss-120b"}
# local vLLM checkpoints (FP8 Qwen fits 1x A100-40GB; gpt-oss ships MXFP4)
VLLM_MODELS = {"qwen3.8-27b": "Qwen/Qwen3.8-27B-FP8", "gpt-oss-120b": "openai/gpt-oss-120b"}
PROVIDER = "cerebras"
TEMPERATURE, N_SAMPLES, MAX_TOKENS = 0.7, 2, 2000
VLLM_MAX_TOKENS, VLLM_SEED = 512, 0
MODALITY = {"derm7pt": "a dermoscopic image", "skincon": "a clinical photo"}

# Few-shot bank: conditions that are never Derm7pt/SkinCon labels are picked per
# dataset at runtime (first two not in the subject list).
FEWSHOT = {
    "psoriasis": {
        "important": ["well-demarcated red plaque", "silvery white scale",
                      "thickened skin", "symmetric distribution"],
        "around": ["elbows and knees", "scalp", "pitted nails", "dry surrounding skin"],
        "superclass": ["inflammatory skin disease", "papulosquamous disorder"]},
    "tinea corporis": {
        "important": ["ring-shaped red patch", "raised scaly border",
                      "central clearing", "expanding edge"],
        "around": ["trunk or limbs", "moist skin folds", "satellite lesions"],
        "superclass": ["fungal skin infection", "dermatophytosis"]},
    "vitiligo": {
        "important": ["depigmented white patch", "sharp borders",
                      "symmetric white areas", "white hairs in patch"],
        "around": ["face and hands", "normal surrounding skin", "periorificial skin"],
        "superclass": ["pigmentation disorder", "autoimmune skin disease"]},
    "molluscum contagiosum": {
        "important": ["dome-shaped papule", "central umbilication",
                      "pearly surface", "flesh-colored bump"],
        "around": ["clustered papules", "skin folds", "surrounding eczema"],
        "superclass": ["viral skin infection", "poxvirus infection"]},
}

INSTR = {
    "important": 'List the most important visual features for recognizing "{s}" in {m}:',
    "around": 'List the things most commonly seen on the skin around "{s}" in {m}:',
    "superclass": 'Give superclasses for the skin condition "{s}":',
}
SYSTEM = ("You are a dermatologist. Answer ONLY with a bulleted list, one item per line "
          "starting with '-'. Each item is a short phrase of at most 30 characters. Never "
          "name the condition itself. For feature lists, give only things visible in the "
          "image (no age, symptoms, history, or genetics).")


def subjects(ds: str) -> list[str]:
    if ds == "derm7pt":
        diag = {r["diagnosis"] for r in csv.DictReader(open(WS / "derm7pt/meta/meta.csv"))}
        # melanoma thickness grades are not visual names → one "melanoma"; drop "miscellaneous"
        names = {"melanoma" if d.startswith("melanoma (") and "situ" not in d
                 else "melanoma in situ" if "situ" in d else d for d in diag}
        names.discard("miscellaneous")
        return sorted(names)
    if ds == "skincon":
        fz = {r["md5hash"]: r for r in csv.DictReader(open(WS / "skincon/meta/fitzpatrick17k.csv"))}
        ann = [r for r in csv.DictReader(open(WS / "skincon/meta/annotations_fitzpatrick17k.csv"))
               if r["Do not consider this image"] != "1"]
        return sorted({fz[r["ImageID"].removesuffix(".jpg")]["label"] for r in ann})
    raise ValueError(ds)


def build_prompt(ptype: str, subject: str, ds: str, shots: list[str]) -> str:
    m = MODALITY[ds]
    blocks = [INSTR[ptype].format(s=ex, m=m) + "\n\n" + "\n".join(f"-{x}" for x in FEWSHOT[ex][ptype])
              for ex in shots]
    return "\n\n".join(blocks + [INSTR[ptype].format(s=subject, m=m)])


def call(model_id: str, prompt: str) -> dict:
    for attempt in range(5):
        try:
            r = requests.post(ROUTER, timeout=300,
                              headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"},
                              json={"model": f"{model_id}:{PROVIDER}",
                                    "messages": [{"role": "system", "content": SYSTEM},
                                                 {"role": "user", "content": prompt}],
                                    "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS})
            if r.ok:
                d = r.json()
                return {"text": d["choices"][0]["message"].get("content") or "",
                        "served_model": d.get("model"),
                        "provider": r.headers.get("x-inference-provider"),
                        "usage": d.get("usage")}
            err = f"{r.status_code} {r.text[:200]}"
        except requests.RequestException as e:
            err = repr(e)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{model_id}: {err}")


def _final_text(slug: str, text: str) -> str:
    """Keep only the final answer (drop any reasoning channel / think block)."""
    if slug.startswith("gpt-oss"):
        # decoded with skip_special_tokens=False: harmony channels are explicit
        if "<|channel|>final<|message|>" not in text:
            return ""  # no final channel (e.g. truncated inside analysis)
        text = text.split("<|channel|>final<|message|>")[-1]
        for tok in ("<|return|>", "<|end|>", "<|call|>"):
            text = text.split(tok)[0]
        return text.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def run_vllm(a, slug: str, jobs: list[tuple[str, str, str]]) -> dict:
    """jobs = [(ptype, subject, user_prompt)] → {(ptype, subject): [final_text]*n} + meta."""
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    hf_id = a.hf_id or VLLM_MODELS[slug]
    # Resolve the local snapshot dir via refs/main directly: snapshot_download
    # (local_files_only) rejects the gpt-oss snapshot, whose original/ + metal/
    # files were deliberately not downloaded (vLLM doesn't need them).
    repo = Path(os.environ["HF_HOME"]) / "hub" / f"models--{hf_id.replace('/', '--')}"
    revision = (repo / "refs" / "main").read_text().strip()
    local = str(repo / "snapshots" / revision)
    assert (Path(local) / "config.json").exists(), local
    kw = dict(model=local, tokenizer=local, tensor_parallel_size=a.tp,
              max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem_util,
              seed=VLLM_SEED, generation_config="vllm", enforce_eager=a.enforce_eager,
              max_num_seqs=a.max_num_seqs)
    if a.dtype:
        kw["dtype"] = a.dtype
    if slug.startswith("qwen"):
        kw["language_model_only"] = True  # text-only use of a VL arch: skip vision tower
        ctk = {"enable_thinking": False}
        extra = {}
    else:
        ctk = {"reasoning_effort": "low"}
        extra = {"skip_special_tokens": False}
    extra["watermarking"] = False  # explicit; no engine watermark configured anyway
    llm = LLM(**kw)
    sp = SamplingParams(n=N_SAMPLES, temperature=TEMPERATURE, top_p=1.0, top_k=0,
                        max_tokens=VLLM_MAX_TOKENS, seed=VLLM_SEED, **extra)
    convs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]
             for _, _, p in jobs]
    outs = llm.chat(convs, sp, chat_template_kwargs=ctk, use_tqdm=True)
    res, finish, n_empty = {}, {}, 0
    raw_debug = {}
    for (ptype, subj, _), o in zip(jobs, outs):
        texts = [_final_text(slug, c.text) for c in o.outputs]
        n_empty += sum(t == "" for t in texts)
        for c in o.outputs:
            finish[c.finish_reason] = finish.get(c.finish_reason, 0) + 1
        res[(ptype, subj)] = texts
        if any(t == "" for t in texts):
            raw_debug[f"{ptype}|{subj}"] = [c.text for c in o.outputs]
    cfg = llm.llm_engine.vllm_config.model_config
    meta = {"backend": "vllm", "hf_id": hf_id, "revision": revision, "local_path": local,
            "vllm_version": vllm.__version__, "torch_version": torch.__version__,
            "torch_cuda": torch.version.cuda, "dtype": str(cfg.dtype),
            "quantization": cfg.quantization, "tensor_parallel_size": a.tp,
            "max_model_len": a.max_model_len, "gpu_memory_utilization": a.gpu_mem_util,
            "enforce_eager": a.enforce_eager, "max_num_seqs": a.max_num_seqs,
            "partition": os.environ.get("SLURM_JOB_PARTITION"), "chat_template_kwargs": ctk,
            "sampling": {"n": N_SAMPLES, "temperature": TEMPERATURE, "top_p": 1.0,
                         "top_k": "disabled", "max_tokens": VLLM_MAX_TOKENS,
                         "seed": VLLM_SEED, **extra},
            "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "env": {k: v for k, v in os.environ.items()
                    if k.startswith(("VLLM_USE", "HF_HUB_OFFLINE", "TIKTOKEN"))},
            "n_prompts": len(jobs), "finish_reasons": finish, "n_empty_final": n_empty,
            "empty_final_raw": raw_debug}
    return res, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=tuple(MODALITY))
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--backend", choices=("hf_router", "vllm"), default="vllm")
    ap.add_argument("--hf-id", default=None, help="vllm: override checkpoint (fallback only)")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem-util", type=float, default=0.9)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--max-num-seqs", type=int, default=32)
    a = ap.parse_args()
    if a.backend == "vllm":
        assert len(a.models) == 1, "vllm backend: one model per process/job"
    ds = a.dataset
    subs = subjects(ds)
    shots = [c for c in FEWSHOT if c not in subs][:2]
    assert len(shots) == 2, "not enough out-of-label-set few-shot conditions"
    out = REPO / "experiments" / f"{ds}_concepts"
    prov_path = out / "provenance.json"
    run = {"started": dt.datetime.now().isoformat(timespec="seconds"), "dataset": ds,
           "subjects": subs, "fewshot": shots, "system": SYSTEM, "instr": INSTR,
           "temperature": TEMPERATURE, "n_samples": N_SAMPLES, "backend": a.backend,
           "models": {}}
    if a.backend == "hf_router":
        run.update(max_tokens=MAX_TOKENS, provider_pinned=PROVIDER)
    else:
        slug = a.models[0]
        files = {pt: out / "raw" / slug / f"{pt}.json" for pt in INSTR}
        done = {pt: json.loads(f.read_text()) if f.exists() else {} for pt, f in files.items()}
        jobs = [(pt, s, build_prompt(pt, s, ds, shots)) for pt in INSTR for s in subs
                if s not in done[pt]]
        if jobs:
            res, meta = run_vllm(a, slug, jobs)
            for (pt, s), texts in res.items():
                done[pt][s] = texts
            for pt, f in files.items():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(done[pt], indent=1))
                print(f"[{slug}] {pt}: {len(done[pt])} subjects", flush=True)
            run["models"][slug] = meta
            print(f"[{slug}] finish={meta['finish_reasons']} empty_final={meta['n_empty_final']}")
        else:
            print(f"[{slug}] all subjects done, nothing to generate")
            return
    for slug in (a.models if a.backend == "hf_router" else []):
        mid = MODELS[slug]
        served = set()
        for ptype in INSTR:
            f = out / "raw" / slug / f"{ptype}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            done = json.loads(f.read_text()) if f.exists() else {}
            for s in subs:
                if s in done:
                    continue
                prompt = build_prompt(ptype, s, ds, shots)
                res = [call(mid, prompt) for _ in range(N_SAMPLES)]
                done[s] = [r["text"] for r in res]
                served |= {(r["served_model"], r["provider"]) for r in res}
                f.write_text(json.dumps(done, indent=1))
            print(f"[{slug}] {ptype}: {len(done)} subjects", flush=True)
        run["models"][slug] = {"hf_id": mid, "served": sorted(map(list, served))}
    run["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ".provenance.lock", "w") as lk:  # model jobs may finish concurrently
        fcntl.flock(lk, fcntl.LOCK_EX)
        prov = json.loads(prov_path.read_text()) if prov_path.exists() else {"runs": []}
        prov["runs"].append(run)
        prov_path.write_text(json.dumps(prov, indent=1))
    print(f"[done] {out}")


if __name__ == "__main__":
    main()

"""One-off: regenerate corrected transductive summaries from the already-saved
adapted weights (proj.pt/head.pt), after the run_conda.py eval-protocol fix.
Forward-only, CPU — no re-adaptation. Validates faithfulness against the old
inductive `acc_adapted` (which was the full-50k number the broken run recorded).
"""
import json, sys, torch
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(REPO/"src")); sys.path.insert(0, str(HERE))
import exp_common as common
from cache_emb import emb_root
from cbm.dcbm.pipeline import stratified_sampler
from common.seeding import set_all_seeds

cfg = common.load_cfg(); dataset, sev = cfg["dataset"], int(cfg["severity"])
dev = "cpu"
root = emb_root(dataset)
sub = torch.load(root/"subset.pt", map_location="cpu")
ids, labels, classes = sub["ids"], sub["y"], sub["classes"]

def acc(shim, emb, y, bs=20000):
    hits=0
    with torch.no_grad():
        for i in range(0,len(emb),bs):
            lg=shim(emb[i:i+bs])[0]; hits+=int((lg.argmax(1)==y[i:i+bs]).sum())
    return hits/len(emb)

emb_cache={}
def get_emb(corr):
    if corr not in emb_cache:
        emb_cache[corr]=torch.load(root/f"{corr}_sev{sev}.pt",map_location="cpu")["clip_emb"]
    return emb_cache[corr]

cells=sorted((HERE/"adapt").rglob("summary.json"))
val_rows=[]; n=0
for p in cells:
    d=json.loads(p.read_text())
    cbm,method,corr,seed=d["cbm"],d["method"],d["corruption"],int(d["seed"])
    cbm_cfg=cfg["cbms"][cbm]
    emb=get_emb(corr)
    set_all_seeds(seed)
    _,ai=stratified_sampler(ids,labels,n_per_class=int(cfg["eval"]["n_adapt_per_class"]),
                            n_classes=cfg["eval"]["n_classes"], seed=seed)
    ai=torch.as_tensor(ai,dtype=torch.long); emb_a=emb[ai]; y_a=labels[ai]
    shim=common.load_shim(cbm,cbm_cfg,"robust512",seed,device=dev).eval()
    acc_stock=acc(shim,emb_a,y_a)
    stride=max(1,len(emb)//8000); idx=torch.arange(0,len(emb),stride)[:8000]
    acc_stock_full=acc(shim,emb[idx],labels[idx])
    # load saved adapted weights
    pp,hp=p.parent/"proj.pt", p.parent/"head.pt"
    if pp.exists():
        with torch.no_grad(): shim.proj.weight.copy_(torch.load(pp,map_location=dev)["weight"])
    if hp.exists():
        w=torch.load(hp,map_location=dev)
        with torch.no_grad():
            shim.classifier.weight.copy_(w["weight"])
            if w.get("bias") is not None and shim.classifier.bias is not None:
                shim.classifier.bias.copy_(w["bias"])
    acc_adapt=acc(shim,emb_a,y_a)
    acc_adapt_full=acc(shim,emb[idx],labels[idx])
    # faithfulness: reconstructed inductive vs old recorded (old acc_adapted was full-50k)
    old=d.get("acc_adapted")
    if old is not None: val_rows.append(abs(acc_adapt_full-old))
    d.update({"n_eval":int(ai.numel()), "acc_stock_corrupt":acc_stock, "acc_adapted":acc_adapt,
              "delta":acc_adapt-acc_stock, "n_eval_full":int(idx.numel()),
              "acc_stock_corrupt_full":acc_stock_full, "acc_adapted_full":acc_adapt_full,
              "delta_full":acc_adapt_full-acc_stock_full, "reeval":"transductive_from_saved_weights"})
    p.write_text(json.dumps(d,indent=2)); n+=1
    if n%30==0: print(f"  {n}/{len(cells)}",flush=True)

import statistics as st
print(f"done {n} cells. faithfulness |reconstructed_inductive - old_recorded|: "
      f"mean={st.mean(val_rows):.4f} max={max(val_rows):.4f} (want ~0)")

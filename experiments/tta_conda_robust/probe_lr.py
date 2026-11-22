"""GPU probe (one-off): (1) verify vectorised mahalanobis_loss == old loop,
(2) sweep CSA/LPA lr at 10/class, transductive eval, to lock config lr values.
Run via extract_gpu.sbatch. Prints a table; writes nothing.
"""
import sys, time, torch
from pathlib import Path
HERE=Path(__file__).resolve().parent; REPO=HERE.parents[1]
sys.path.insert(0,str(REPO/"src")); sys.path.insert(0,str(HERE))
import exp_common as common
from cache_emb import emb_root
from cbm.dcbm.pipeline import stratified_sampler
from recovery.conda.adaptations import adapt_cell
from recovery.conda.mahalanobis import mahalanobis_loss, mahalanobis_distance
from references.zs_text import (
    clip_zero_shot_logits, encode_class_text, pseudo_label_ensemble)
from common.seeding import set_all_seeds

dev="cuda"; cfg=common.load_cfg(); sev=int(cfg["severity"]); dataset=cfg["dataset"]
root=emb_root(dataset); sub=torch.load(root/"subset.pt",map_location="cpu")
ids,labels,classes=sub["ids"],sub["y"],sub["classes"]

# ---- (1) equivalence check: vectorised vs explicit loop, random small case ----
def old_loop_loss(x,y,stats):
    means_y=torch.stack([stats["mean"][int(v)] for v in y])
    prec_y =torch.stack([stats["precision"][int(v)] for v in y])
    intra=mahalanobis_distance(x,means_y,prec_y)
    C=len(stats["mean"]); B=x.shape[0]; parts=[]
    for c in range(C):
        mc=stats["mean"][c].unsqueeze(0).expand(B,-1)
        pc=stats["precision"][c].unsqueeze(0).expand(B,-1,-1)
        parts.append(mahalanobis_distance(x,mc,pc))
    inter=torch.stack(parts).sum(0)-intra; inter=inter/(C-1)
    return 3*torch.log(intra)-torch.log(inter)
set_all_seeds(0)
Ck,K,B=8,512,5
mm=[torch.randn(K,device=dev) for _ in range(Ck)]
pp=[]
for _ in range(Ck):
    A=torch.randn(K,K,device=dev); pp.append(A@A.t()/K+torch.eye(K,device=dev))
st={"mean":mm,"precision":pp}
xx=torch.randn(B,K,device=dev)+3; yy=torch.randint(0,Ck,(B,),device=dev)
st2={"mean":mm,"precision":pp}  # fresh (no cache) for old-loop
lv=mahalanobis_loss(xx,yy,st); lo=old_loop_loss(xx,yy,st2)
print(f"[equiv] max|vectorised - loop| = {(lv-lo).abs().max().item():.3e}  (want ~0)",flush=True)

# ---- (2) lr sweep, transductive, 10/class ----
def load_ss(cbm,seed):
    b=torch.load(common.source_stats_path(cbm,"robust512",seed),map_location=dev,weights_only=False)
    return {"mean":[m.to(dev).float() for m in b["means"]],
            "precision":[p.to(dev).float() for p in b["precisions"]]}
cc=cfg["conda"]; N_PC=10
from corruptions.corruption_eval import _load_clip
clip_model,_=_load_clip(dev)
tf=encode_class_text(clip_model, common.clip_zs_class_names(dataset,classes), device=dev)

def run(cbm,corr,method,lr,seed=0):
    cbm_cfg=cfg["cbms"][cbm]
    emb=torch.load(root/f"{corr}_sev{sev}.pt",map_location="cpu")["clip_emb"]
    set_all_seeds(seed)
    _,ai=stratified_sampler(ids,labels,n_per_class=N_PC,n_classes=None,seed=seed)
    ai=torch.as_tensor(ai,dtype=torch.long)
    emb_a=emb[ai].to(dev); y_a=labels[ai].to(dev)
    zs=clip_zero_shot_logits(emb_a,tf).cpu()
    shim=common.load_shim(cbm,cbm_cfg,"robust512",seed,device=dev).eval()
    with torch.no_grad():
        lp=shim(emb_a)[0].cpu()
        a0=(shim(emb_a)[0].argmax(1)==y_a).float().mean().item()
    py=pseudo_label_ensemble(zs,lp).to(dev)
    ss=load_ss(cbm,seed) if "csa" in method else None
    t=time.time()
    adapt_cell(shim,cell=method,clip_emb=emb_a,pseudo_y=py,source_stats_torch=ss,
        n_steps=int(cc["n_steps"]),batch_size=int(cc["batch_size"]),
        lr_csa=lr,lr_lpa=lr,reg_frob_coeff=float(cc["reg_frob_coeff"]),
        reg_elastic_coeff=float(cc["reg_elastic_coeff"]),elastic_alpha=float(cc["elastic_alpha"]),
        log_every=0,seed=seed)
    with torch.no_grad():
        a1=(shim(emb_a)[0].argmax(1)==y_a).float().mean().item()
    dproj=torch.linalg.matrix_norm(shim.proj.weight.detach()-torch.eye(shim.K,device=dev),ord="fro").item()
    pl=(zs.argmax(1).to(dev)==y_a).float().mean().item()
    print(f"  {cbm:9s} {corr:13s} {method:7s} lr={lr:<7} stock={a0:.3f} adapt={a1:.3f} "
          f"d={a1-a0:+.3f} |proj-I|={dproj:6.1f} pseudo={pl:.3f} ({time.time()-t:.0f}s)",flush=True)

print("=== lr sweep (transductive, 10/class, seed0) ===",flush=True)
for cbm in ["dcbm","lfcbm","pcbm_mmL"]:
    for lr in [1e-2,1e-3,1e-4]:
        run(cbm,"patch_masking","csa",lr)
    for lr in [1e-2,1e-3]:
        run(cbm,"patch_masking","lpa",lr)
print("done",flush=True)

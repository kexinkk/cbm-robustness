"""R1-4 MLP probe grid check (2026-10-25): clean z fit -> val accuracy of MLP / residual-MLP probes vs
the linear probe, to pick a grid where the MLP is not weaker than linear. Validation only, no test.
    python mlp_probe_grid_check.py <dataset> <linear l2>
"""
import sys, time
from pathlib import Path
import torch, yaml
REPO = Path(".")
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "experiments/cub_failure_analysis"))
from decomposition import decomposition as dec
from cbm.families import Family
from run_failure_analysis import _align

ds = sys.argv[1]
cfg = yaml.safe_load(open(REPO / f"experiments/{ds}_failure_analysis/config.yaml"))
F = Family(ds, "dcbm", device="cuda")
fit_ids, y_fit = F.fit_subset()
ids_tr, x_tr, _ = F.clean("train")
z_fit = _align(fit_ids, {i: k for k, i in enumerate(ids_tr)}, x_tr)
_, z_va, y_va = F.clean("val")
nva = cfg["probe"].get("val_per_class")
if nva:
    g = torch.Generator().manual_seed(0)
    keep = torch.cat([(y_va == c).nonzero(as_tuple=True)[0][torch.randperm(int((y_va == c).sum()), generator=g)[:nva]]
                      for c in y_va.unique()])
    z_va, y_va = z_va[keep], y_va[keep]
C = int(y_fit.max()) + 1
Xtr, Xva = dec._standardize(z_fit.float(), z_va.float())
lin = dec.probe_acc(z_fit, y_fit, z_va, y_va, C, l2=float(sys.argv[2]), seed=0, device="cuda",
                    max_iter=cfg["probe"]["max_iter"])
print(f"{ds} linear val {lin:.4f}", flush=True)


class Res(torch.nn.Module):
    def __init__(self, d, h, c):
        super().__init__()
        self.lin = torch.nn.Linear(d, c)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Linear(h, c))
        torch.nn.init.zeros_(self.mlp[2].weight); torch.nn.init.zeros_(self.mlp[2].bias)
    def forward(self, x):
        return self.lin(x) + self.mlp(x)


def run(kind, wd, ep, drop=0.0, lr=1e-3, h=1024, bs=512):
    torch.manual_seed(0)
    X, y = Xtr.cuda(), y_fit.long().cuda()
    d = X.shape[1]
    net = (Res(d, h, C) if kind == "res" else
           torch.nn.Sequential(torch.nn.Dropout(drop), torch.nn.Linear(d, h), torch.nn.GELU(),
                               torch.nn.Dropout(drop), torch.nn.Linear(h, C))).cuda()
    steps = ep * -(-len(X) // bs)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    gen = torch.Generator(device="cuda").manual_seed(0)
    net.train()
    for _ in range(ep):
        perm = torch.randperm(len(X), generator=gen, device="cuda")
        for k in range(0, len(X), bs):
            b = perm[k:k + bs]
            loss = torch.nn.functional.cross_entropy(net(X[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad():
        acc = dec.score(net(Xva.cuda()), y_va)
    print(f"{ds} {kind:4s} wd={wd:<5g} ep={ep:<4d} drop={drop:.1f} val {acc:.4f} (Δ lin {acc - lin:+.4f})", flush=True)


t0 = time.time()
for wd in (0.1, 1.0, 3.0, 10.0):
    for ep in (10, 20, 50):
        run("mlp", wd, ep)
for drop in (0.2, 0.5):
    for ep in (20, 50):
        run("mlp", 1.0, ep, drop=drop)
for wd in (0.1, 1.0, 10.0):
    for ep in (10, 20, 50):
        run("res", wd, ep)
print(f"{time.time() - t0:.0f}s")

"""Paired boundary-versus-interior intervention for the original 10k GMM protocol."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch

import numpy as np
import torch

import identity_sampling as base
import toy

OUT = Path("runs/boundary_coverage_v1")
FAMILIES = ("boundary", "interior")
ALPHAS = (0, 5, 10, 20, 50, 100)
SEEDS = range(8)
METRICS = ("map_mse_per_coordinate", "sw2", "off_mode", "mode_tv", "boundary_residual_energy")
MATCH = {"EMD": "data", "LMD": "noise"}
MISMATCH = {"EMD": "noise", "LMD": "data"}
ORIGINAL_TIMES = base.times


def mixed(draws, ident, family, percent):
    start = ORIGINAL_TIMES(draws, MISMATCH[ident])
    if not percent:
        return start
    alpha = percent / 100
    location = draws[:, 1:2]
    if family == "boundary":
        added = ORIGINAL_TIMES(draws, MATCH[ident])
    else:
        # Conditional on location < alpha, location / alpha is uniform.
        interior = draws.clone()
        interior[:, 1:2] = (location / alpha).clamp(max=1)
        added = ORIGINAL_TIMES(interior, "uniform")
    return tuple(torch.where(location < alpha, dst, src) for src, dst in zip(start, added))


def validate():
    draws = torch.rand(4096, 4, generator=toy.generator(314159, "cpu"))
    diagonal = draws[:, 2:3] < .5
    for ident in base.IDENTITIES:
        for family in FAMILIES:
            endpoint = MATCH[ident] if family == "boundary" else "uniform"
            assert all(torch.equal(a, b) for a,b in zip(mixed(draws,ident,family,100),base.times(draws,endpoint)))
            for percent in ALPHAS:
                r,t = mixed(draws,ident,family,percent)
                assert torch.allclose((t-r)[~diagonal],draws[:,0:1][~diagonal],atol=1e-7,rtol=0)
                assert torch.equal(r[diagonal],draws[:,3:4][diagonal])
                assert torch.equal(t[diagonal],r[diagonal])
                assert ((r>=0)&(t<=1+1e-7)&(t>=r)).all()


def endpoint_dir(ident, family, percent, seed):
    strategy = MISMATCH[ident] if percent==0 else MATCH[ident] if family=="boundary" else "uniform"
    return base.ROOT/f"{ident}_{strategy}_seed{seed}"


def audit(device):
    expected = dict(source=base.digest(base.__file__), toy_source=base.digest(toy.__file__),
                    reference_sha256=base.digest(base.REFERENCE), width=128, lr=.0003, diagonal=.5,
                    precision="fp32", adam="fused", block=base.BLOCK, steps=10000, eval_every=1000, batch=1024,
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device))
    for i in base.IDENTITIES:
        for s in SEEDS:
            for strategy in (MATCH[i],MISMATCH[i],"uniform"):
                path=base.ROOT/f"{i}_{strategy}_seed{s}"
                cfg=json.loads((path/"config.json").read_text())
                assert all(cfg[k]==v for k,v in expected.items()),path
                st=torch.load(path/"last.pt",map_location="cpu",weights_only=True)
                assert st["step"]==10000 and st["history"][-1]["step"]==10000,path
    protocol={k:v for k,v in expected.items() if k not in ("steps","batch","eval_every")}
    protocol.update(intervention_source=base.digest(__file__), alphas_percent=list(ALPHAS), seeds=list(SEEDS),
                    history="Fresh 10k training with original paired generators; audited pure endpoints reused")
    return protocol


@torch.no_grad()
def path_reference(ref, device):
    # Double-precision Teacher trajectory at a grid nested under step halving.
    gmm=toy.GMM(device,dtype=torch.float64)
    z=ref["noise"][:256].double()
    path=[z]
    for k in range(256,0,-1):
        z=gmm.flow(z,k/256,(k-1)/256,steps=2)
        path.append(z)
    assert ((z-ref["oracle"][:256]).square().mean().item()<1e-8)
    return torch.stack(path[::-1]).float()


@torch.no_grad()
def measure(unit, ident, path, ref, device):
    state=torch.load(unit/"last.pt",map_location=device,weights_only=True)
    assert state["step"]==10000
    model=toy.MeanFlow(128).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    gmm=toy.GMM(device)
    score,_=base.evaluate(model,gmm,ref)
    time=torch.arange(257,device=device,dtype=torch.float32)/256
    n=path.shape[1]
    tt=time.repeat_interleave(n)[:,None]
    z=path.flatten(0,1) if ident=="EMD" else path[-1].repeat(257,1)
    r,t=(torch.zeros_like(tt),tt) if ident=="EMD" else (tt,torch.ones_like(tt))
    v=torch.cat([base.residual(model,gmm,ident,*args) for args in zip(z.split(4096),r.split(4096),t.split(4096))])
    v=v.reshape(257,n,2).double()
    energy=v.square().mean((1,2))
    integral=-torch.trapz(v,dx=1/256,dim=0)
    target=toy.generate(model,path[-1],1).double()-path[0].double()
    score.update(boundary_residual_energy=torch.trapz(energy,dx=1/256).item(),
                 boundary_energy_refinement_gap=abs(torch.trapz(energy[::2],dx=1/128).item()-torch.trapz(energy,dx=1/256).item()),
                 boundary_residual_net_mse=integral.square().mean().item())
    if ident=="EMD":
        score["emd_integral_error_mse"]=(integral-target).square().mean().item()
        score["emd_integral_relative_l2"]=((integral-target).norm()/target.norm()).item()
    return score


def worker(rank):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cuda:0")
    validate()
    protocol=audit(device)
    ref=base.reference(base.REFERENCE,device)
    path=path_reference(ref,device)
    # Complete the preregistered 10% comparison first, then the remaining doses.
    for percent in (10,0,100,5,20,50):
        for ident in base.IDENTITIES:
            for seed in range(rank,8,2):
                for family in FAMILIES:
                    name=f"{ident}_{family}_a{percent:03d}_seed{seed}"
                    out=OUT/name
                    if (out/"metrics.json").exists():
                        continue
                    out.mkdir(exist_ok=True,parents=True)
                    reused=percent in (0,100)
                    if reused:
                        unit=endpoint_dir(ident,family,percent,seed)
                    else:
                        unit=out
                        sampler=lambda draws,unused: mixed(draws,ident,family,percent)
                        # The mixture calls the original sampler for the pure branches.
                        with patch.object(base,"times",sampler):
                            base.run(unit,ident,name,seed,ref,protocol)
                    score=measure(unit,ident,path,ref,device)
                    toy.atomic_json(out/"metrics.json",dict(identity=ident,family=family,alpha_percent=percent,
                                    seed=seed,reused_endpoint=reused,checkpoint=str(unit/"last.pt"),**score))
                    print("complete",name,flush=True)


def write(name, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        writer.writerows(rows)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows=[json.loads((OUT/f"{i}_{fam}_a{a:03d}_seed{s}"/"metrics.json").read_text())
          for i in base.IDENTITIES for fam in FAMILIES for a in ALPHAS for s in SEEDS]
    write("per_seed.csv",rows)
    keyed={(r["identity"],r["family"],r["alpha_percent"],r["seed"]):r for r in rows}
    summary=[]
    contrasts=[]
    for i in base.IDENTITIES:
        for a in ALPHAS:
            for metric in METRICS:
                for fam in FAMILIES:
                    vals=[keyed[i,fam,a,s][metric] for s in SEEDS]
                    summary.append(dict(identity=i,family=fam,alpha_percent=a,metric=metric,mean=mean(vals),sd=stdev(vals)))
                    vals=[v-keyed[i,fam,0,s][metric] for s,v in zip(SEEDS,vals)]
                    contrasts.append((i,a,metric,f"{fam}_minus_mismatch",vals))
                vals=[keyed[i,"boundary",a,s][metric]-keyed[i,"interior",a,s][metric] for s in SEEDS]
                contrasts.append((i,a,metric,"boundary_minus_interior",vals))
    write("summary.csv",summary)
    write("paired_per_seed.csv",[dict(identity=i,alpha_percent=a,metric=m,contrast=c,seed=s,delta=v)
                                for i,a,m,c,vals in contrasts for s,v in zip(SEEDS,vals)])
    write("paired_contrasts.csv",[dict(identity=i,alpha_percent=a,metric=m,contrast=c,mean=mean(v),sd=stdev(v),
                                      ci95_low=mean(v)-2.364624251*stdev(v)/np.sqrt(len(v)),
                                      ci95_high=mean(v)+2.364624251*stdev(v)/np.sqrt(len(v)),
                                      lower_seeds=sum(x<0 for x in v)) for i,a,m,c,v in contrasts])
    fig,axes=plt.subplots(3,2,figsize=(9,8),layout="constrained",sharex=True)
    for col,i in enumerate(base.IDENTITIES):
        for ax,metric in zip(axes[:,col],("map_mse_per_coordinate","boundary_residual_energy","sw2")):
            for fam in FAMILIES:
                group=[r for r in summary if (r["identity"],r["family"],r["metric"])==(i,fam,metric)]
                ax.errorbar(ALPHAS,[r["mean"] for r in group],yerr=[r["sd"] for r in group],marker="o",capsize=3,label=fam)
            ax.set(title=i,ylabel=metric)
            ax.grid(alpha=.2)
    axes[0,0].legend()
    for ax in axes[-1]: ax.set_xlabel("Replacement among non-diagonal samples (%)")
    for ext in ("png","pdf"): fig.savefig(OUT/f"boundary_vs_interior.{ext}",dpi=180)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("worker","report"))
    parser.add_argument("--worker",type=int,choices=(0,1),default=0)
    args=parser.parse_args()
    if args.mode=="worker": worker(args.worker)
    else: report()

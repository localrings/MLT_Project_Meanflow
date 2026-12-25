"""CIFAR post-training diagnostics. All model inputs are pinned to the archived 5k run."""
import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT))
import numpy as np
import torch
from torchvision.utils import save_image
import core as c
import evaluation as ev

SAMPLERS = ("data", "beta_left", "uniform", "beta_right", "noise")
JOBS = [(i,s,k) for k in range(3) for s in SAMPLERS for i in ("EMD","LMD")]
NFES = (1,2,4,8)


def label(job):
    return "%s_%s_seed%d" % job


def archive(job):
    return c.BIG / "budget10k_fp32" / label(job) / "latest.pt"


def original(job):
    return PROJECT / "budget10k/results"


def audit():
    cfg = c.read(PROJECT / "budget10k/results/protocol.json")
    assert cfg["precision"] == "fp32" and cfg["steps"] == 10000
    for folder in (PROJECT, PROJECT/"beta5k"):
        for file, digest in c.read(folder/"results/protocol.json")["sources"].items():
            assert c.sha(folder/file) == digest, file
    for file,key in ((c.BIG/"teacher.pth","teacher_sha256"),(c.BIG/"reference_5k_128.pt","reference_sha256"),
                     (c.BIG/"real_stats.npz","fid_stats_sha256"),
                     (c.BIG/"torch-cache/hub/checkpoints/pt_inception-2015-12-05-6726825d.pth","inception_sha256")):
        assert c.sha(file) == cfg[key], file
    parent = PROJECT / "results/cifar10_diagnostics_5k"
    parent_cfg = c.read(parent/"config.json")
    for key in ("teacher_sha256","reference_sha256","fid_stats_sha256","inception_sha256"):
        assert parent_cfg["original_config"][key] == cfg[key]
    for key,value in dict(nfe=list(NFES),noise_seed=9217,fid_n=5000,map_n=128,grid_n=256,
                          grid_spacing=.1,residual_batch=4,integral_n=16,
                          integral_subintervals=[40,80,160,320,640]).items():
        assert parent_cfg[key] == value, key
    inventory = {}
    for job in JOBS:
        p = archive(job)
        st = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
        assert st["job"] == job and st["step"] == 10000 and st["model"]
        digest = c.sha(original(job)/"protocol.json")
        assert st["protocol"] == digest
        assert c.read(original(job)/label(job)/"done.json")["updates"] == 10000
        inventory[label(job)] = dict(path=str(p.resolve()),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,protocol=digest)
        del st
    c.dump(ROOT/"config.json",dict(checkpoints=inventory,original_config=cfg,nfe=NFES,noise_seed=9217,
           fid_n=5000,map_n=128,grid_n=256,grid_spacing=.1,residual_batch=4,integral_n=16,
           integral_subintervals=[40,80,160,320,640],step=10000,
           parametrization="Phi=z-(t-r)*u; v=-EMA_net(z,999*(1-t))",
           grid_reference="Reused immutable 5k diagnostic cache; RK4,16 steps per tenth; full-step teacher RK4 64",
           teacher_cache=str(parent),
           metrics="MSE per coordinate; unclipped pixels in model scale; original Inception preprocessing"))


def load_student(net,job):
    tag = c.read(ROOT/"config.json")["checkpoints"][label(job)]
    p = archive(job)
    assert str(p.resolve()) == tag["path"] and p.stat().st_mtime_ns == tag["mtime_ns"] and p.stat().st_size == tag["size"]
    st = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
    assert (st["step"],st["job"],st["protocol"]) == (10000,job,tag["protocol"])
    model = c.Student(net,job[2])
    model.load_state_dict(st["model"],strict=True)
    return model.eval().requires_grad_(False)


def times(z,value):
    return torch.full_like(z[:,0,0,0],value)


def flow(model,z,r,t):
    return z-c.wide(t-r)*model(z,r,t)


def mse(x):
    return x.double().square().mean().item()


def grid_image(path,images):
    save_image(((images[:16]+1)/2).clamp(0,1),path,nrow=4)


def smoke(cpu=False):
    # Use the identical model constructor on the CPU for preflight while GPUs train.
    ctx = patch.object(torch.nn.Module,"cuda",lambda self,*args,**kwargs:self) if cpu else nullcontext()
    with ctx:
        teacher = c.load_teacher()
        model = load_student(teacher,JOBS[0])
    device = next(model.parameters()).device
    ref = ev.reference()
    z = ref["noise"][:2].to(device)
    r,t = times(z,.25),times(z,.625)
    v = c.velocity(teacher,z,t)
    y = flow(model,z,r,t)
    checks = {}
    for identity in ("EMD","LMD"):
        exact = c.residual(model,teacher,z,r,t,identity)
        errors = []
        for h in (.001,.0003,.0001):
            if identity=="EMD":
                fd = -(flow(model,z+h*v,r,t+h)-flow(model,z-h*v,r,t-h))/(2*h)
            else:
                fd = (flow(model,z,r+h,t)-flow(model,z,r-h,t))/(2*h)-c.velocity(teacher,y,r)
            errors.append(math.sqrt(mse(fd-exact)/max(mse(exact),1e-16)))
        assert min(errors)<.10,(identity,errors)
        checks[identity+"_fd_relative_errors"] = errors
    assert torch.equal(ev.sample(model,z,1),flow(model,z,times(z,0),times(z,1)))
    assert torch.equal(flow(model,z,t,t),z)
    two = flow(model,flow(model,z,times(z,.5),times(z,1)),times(z,0),times(z,.5))
    assert torch.allclose(two,ev.sample(model,z,2))
    checks["sample_map_mse"]=mse(two-ref["oracle"][:2].to(device))
    if not cpu:
        # Exercise the actual NFE/FID feature path and a representative cross-residual batch.
        feat=ev.features(ev.feature_net(),two)
        assert feat.shape==(2,2048) and np.isfinite(feat).all()
        zz=ref["noise"][:4].cuda()
        for ident in ("EMD","LMD"):
            assert torch.isfinite(c.residual(model,teacher,zz,times(zz,.2),times(zz,.8),ident)).all()
        checks["map_mse_1nfe_128"]=ev.map_mse(model,ref)
        old=c.read(original(JOBS[0])/label(JOBS[0])/"done.json")["quality"]["1"]
        assert math.isclose(checks["map_mse_1nfe_128"],old["map_mse"],rel_tol=2e-5)
        path_file = ROOT/"integral_path.pt"
        if path_file.is_file():
            path = torch.load(path_file,map_location="cpu",weights_only=True,mmap=True)
            rows = characteristic_metrics(model,teacher,path[::4,:2],(40,80,160))
            assert rows[-1]["relative_l2"] < rows[0]["relative_l2"] and rows[-1]["cosine"] > .99, rows
            checks["characteristic_smoke"] = rows
        checks["peak_GiB"]=torch.cuda.max_memory_allocated()/2**30
    c.dump(ROOT/("smoke_cpu.json" if cpu else "smoke_gpu.json"),checks)


def stats(features):
    mu,cov=ev.moments(features)
    eig,u=np.linalg.eigh(cov)
    return dict(mu=mu,sqrt_cov=(u*np.sqrt(np.maximum(eig,0)))@u.T,trace=np.trace(cov))


def save_array(name,array):
    tmp=ROOT/(name+".tmp.npy")
    np.save(tmp,array)
    tmp.replace(ROOT/(name+".npy"))


def teacher_reference():
    net=c.load_teacher()
    inc=ev.feature_net()
    ref=ev.reference()
    steps=int(ref["steps"])
    z=ref["noise"][:16].cuda()
    base=ev.integrate(net,z,1,0,steps)
    fine=ev.integrate(net,z,1,0,2*steps)
    audit_mse=mse(base-fine)
    assert mse(base-ref["oracle"][:16].cuda())<1e-8 and audit_mse<1e-5
    # Full trajectories at 0.1 for all 256 states. Reuse the verified 16-trajectory cache.
    olddir=PROJECT/"domain5k/results"
    meta=c.read(olddir/"reference.json")
    assert meta["samples"]==16 and meta["rk4_steps_per_tenth"]==16 and meta["noise_seed"]==9217
    assert meta["teacher_sha256"]==c.read(ROOT/"config.json")["original_config"]["teacher_sha256"]
    old=torch.load(olddir/"trajectory.pt",map_location="cpu",weights_only=True)
    paths=[]
    for j,z in enumerate(ev.noise_stream(256)):
        if j==0:
            assert torch.equal(z.cpu(),old[-1])
            paths.append(old)
            continue
        trajectory=[z]
        for t in range(10,0,-1):
            trajectory.append(ev.integrate(net,trajectory[-1],t/10,(t-1)/10,16))
        paths.append(torch.stack(trajectory[::-1]).cpu())
    grid=torch.cat(paths,dim=1)
    assert grid.shape==(11,256,3,32,32) and torch.equal(grid[-1,:128],ref["noise"])
    grid_error=mse(grid[0,:128]-ref["oracle"])
    assert grid_error < 1e-5
    c.save(ROOT/"grid.pt",grid)
    # Fine teacher path on 16 trajectories for signed EMD quadrature, from noise to data.
    z=ref["noise"][:16].cuda()
    traj=[z.cpu()]
    for k in range(640,0,-1):
        z=ev.integrate(net,z,k/640,(k-1)/640,1)
        traj.append(z.cpu())
    c.save(ROOT/"integral_path.pt",torch.stack(traj[::-1]))
    ys=[]; features=[]
    for j,z in enumerate(ev.noise_stream(5000)):
        y=ref["oracle"][16*j:16*(j+1)].cuda() if j<8 else ev.integrate(net,z,1,0,steps)
        ys.append(y.cpu())
        features.append(ev.features(inc,y))
    y=torch.cat(ys)
    f=np.concatenate(features)
    assert y.shape[0]==len(f)==5000 and torch.isfinite(y).all() and np.isfinite(f).all()
    c.save(ROOT/"teacher_5000.pt",y)
    save_array("teacher_features",f)
    grid_image(ROOT/"teacher_samples.png",y)
    real=ev.real_stats()
    fid=ev.frechet(real,*ev.moments(f))
    np.savez(ROOT/"teacher_stats.npz",**stats(f))
    c.dump(ROOT/"teacher_audit.json",dict(teacher_fid5k=fid,samples=len(y),solver="RK4",steps=steps,
        refined_steps=2*steps,solver_audit_n=16,coarse_refined_mse=audit_mse,
        grid_vs_old128_mse=grid_error,grid_samples=256))


def nfe_scores(model,job,inc,ref,real,teacher_y,teacher_f,teacher_stats,out):
    old=c.read(original(job)/label(job)/"done.json")["quality"]["1"]
    assert old["fid_n"]==5000 and old["nfe"]==1
    for n in NFES:
        file=out/f"nfe_{n}.json"
        if file.exists():
            continue
        features=[]
        seconds=pixel_sse=feature_sse=map_sse=0.
        offset=0
        for z in ev.noise_stream(5000):
            start=c.clock()
            y=ev.sample(model,z,n)
            seconds+=c.clock()-start
            if offset==0:
                grid_image(out/f"samples_nfe{n}.png",y)
            f=ev.features(inc,y)
            features.append(f)
            end=offset+len(z)
            diff=y.cpu()-teacher_y[offset:end]
            pixel_sse+=diff.double().square().sum().item()
            feature_sse+=np.square(f.astype(np.float64)-teacher_f[offset:end]).sum()
            if offset<len(ref["noise"]):
                assert torch.equal(z.cpu(),ref["noise"][offset:end])
                map_sse+=diff.double().square().sum().item()
            offset=end
        mu,cov=ev.moments(np.concatenate(features))
        result=dict(nfe=n,map_mse=map_sse/(128*3072),fid_real=ev.frechet(real,mu,cov),
          fid_teacher=ev.frechet(teacher_stats,mu,cov),pixel_mse=pixel_sse/(5000*3072),
          feature_mse=feature_sse/(5000*2048),inference_seconds=seconds,ms_per_image=seconds/5)
        assert all(math.isfinite(v) for v in result.values())
        if n==1:
            assert math.isclose(result["map_mse"],old["map_mse"],rel_tol=2e-5), (job,result,old)
            assert abs(result["fid_real"]-old["fid"])<.05,(job,result,old)
        c.dump(file,result)


def domain_scores(model,teacher,path,job,out):
    rows=[]
    for j in range(11):
        for k in range(j+1):
            values=torch.zeros(4,dtype=torch.float64,device="cuda")
            for src,dst in zip(path[j].split(4),path[k].split(4)):
                z=src.cuda()
                t,r=times(z,j/10),times(z,k/10)
                u=model(z,r,t)
                y=z-c.wide(t-r)*u
                delta=u-c.velocity(teacher,z,t) if k==j else None
                res=[delta,delta] if k==j else [c.residual(model,teacher,z,r,t,i) for i in ("EMD","LMD")]
                for h,v in enumerate([y-dst.cuda(),*res]):
                    values[h]+=v.double().square().mean()*len(z)
                if k==j:
                    values[3]+=delta.double().square().mean()*len(z)
            a,b,d,v=(values/256).tolist()
            assert all(math.isfinite(x) for x in (a,b,d,v))
            rows.append(dict(r=k/10,t=j/10,map_mse=a,eulerian=b,lagrangian=d,velocity_mse=v if k==j else None))
    c.dump(out/"grid.json",rows)


def semigroup(model,ref,out):
    rows=[]
    for k in range(1,10):
        sums=np.zeros(3)
        for z,y in zip(ref["noise"].split(16),ref["oracle"].split(16)):
            z,y=z.cuda(),y.cuda()
            r,s,t=times(z,0),times(z,k/10),times(z,1)
            direct=flow(model,z,r,t)
            via=flow(model,flow(model,z,s,t),r,s)
            sums+=len(z)*np.array([mse(direct-via),mse(direct-y),mse(via-y)])
        a,b,d=sums/len(ref["noise"])
        assert np.isfinite(sums).all()
        rows.append(dict(s=k/10,consistency=a,direct_mse=b,composed_mse=d))
    c.dump(out/"semigroup.json",rows)


def characteristic_metrics(model,teacher,path,counts):
    # d Phi(0,t,x(t))/dt = -R_E(0,t,x(t)) with this average-velocity parametrization.
    n_intervals = len(path)-1
    assert all(n_intervals % n == 0 for n in counts)
    rows=[]
    sums=np.zeros((len(counts),4))
    for batch in path.split(4,dim=1):
        p=batch.cuda()
        target=flow(model,p[-1],times(p[-1],0),times(p[-1],1))-p[0]
        integrated={n:torch.zeros_like(target,dtype=torch.float64) for n in counts}
        for j,z in enumerate(p):
            residual=c.residual(model,teacher,z,times(z,0),times(z,j/n_intervals),"EMD").double()
            for n in counts:
                if j%(n_intervals//n)==0:
                    integrated[n]-=residual*((.5 if j in (0,n_intervals) else 1.)/n)
        for k,n in enumerate(counts):
            pred=integrated[n]
            sums[k]+=len(target)*np.array([mse(target),mse(pred),mse(pred-target),
                (pred*target.double()).mean().item()])
    for n,(target,pred,diff,dot) in zip(counts,sums/path.shape[1]):
        rows.append(dict(intervals=n,actual_mse=target,integral_mse=pred,
            vector_difference_mse=diff,relative_l2=math.sqrt(diff/target),
            cosine=dot/math.sqrt(target*pred)))
    return rows


def characteristic(model,teacher,path,out):
    rows = characteristic_metrics(model,teacher,path,(40,80,160,320,640))
    c.dump(out/"characteristic.json",rows)


def worker(index):
    teacher=c.load_teacher()
    inc=ev.feature_net()
    ref=ev.reference()
    real=ev.real_stats()
    with np.load(ROOT/"teacher_stats.npz") as f:
        teacher_stats=dict(f)
    ty=torch.load(ROOT/"teacher_5000.pt",map_location="cpu",weights_only=True,mmap=True)
    tf=np.load(ROOT/"teacher_features.npy",mmap_mode="r")
    grid=torch.load(ROOT/"grid.pt",map_location="cpu",weights_only=True,mmap=True)
    path=torch.load(ROOT/"integral_path.pt",map_location="cpu",weights_only=True,mmap=True)
    for ix,job in enumerate(JOBS):
        if ix%2!=index:
            continue
        out=ROOT/"raw"/label(job)
        out.mkdir(parents=True,exist_ok=True)
        if (out/"done.json").exists():
            continue
        print("evaluating",job,flush=True)
        model=load_student(teacher,job)
        nfe_scores(model,job,inc,ref,real,ty,tf,teacher_stats,out)
        if not (out/"grid.json").exists():
            domain_scores(model,teacher,grid,job,out)
        if not (out/"semigroup.json").exists():
            semigroup(model,ref,out)
        if job[0]=="EMD" and not (out/"characteristic.json").exists():
            characteristic(model,teacher,path,out)
        c.dump(out/"done.json",dict(job=job,step=10000))
        print("complete", label(job), flush=True)
        del model


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["audit","cpu_smoke","gpu_smoke","teacher","worker"])
    p.add_argument("--index",type=int,choices=[0,1])
    args=p.parse_args()
    c.setup()
    with torch.no_grad():
        if args.mode=="audit":
            audit()
        elif args.mode.endswith("smoke"):
            smoke(cpu=args.mode=="cpu_smoke")
        elif args.mode=="teacher":
            teacher_reference()
        else:
            worker(args.index)

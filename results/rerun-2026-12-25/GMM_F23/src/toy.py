"""Controlled MeanFlow experiment; see TOY_PLAN.txt and README.txt."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import jvp

STRATEGIES = ('data', 'noise', 'center', 'uniform')


def generator(seed, device):
    return torch.Generator(device=device).manual_seed(seed)


class GMM:
    def __init__(self, device, dtype=torch.float32, sigma=0.15):
        angle = torch.arange(8, device=device, dtype=dtype) * math.pi / 4
        self.centers = 2 * torch.stack((angle.cos(), angle.sin()), -1)
        self.sigma = sigma

    def sample(self, n, rng):
        idx = torch.randint(len(self.centers), (n,), generator=rng, device=self.centers.device)
        return self.centers[idx] + self.sigma * torch.randn(
            n, 2, generator=rng, device=self.centers.device, dtype=self.centers.dtype)

    def velocity(self, z, t):
        # t: scalar or [batch,1]; component posterior is analytic.
        t = torch.as_tensor(t, device=z.device, dtype=z.dtype)
        if t.ndim == 0:
            t = t.expand(len(z), 1)
        a = (1-t).square() * self.sigma**2 + t.square()
        diff = z[:, None, :] - (1-t[:, None, :]) * self.centers[None]
        weights = torch.softmax(-diff.square().sum(-1) / (2*a), dim=-1)
        comp = -self.centers[None] + ((t-(1-t)*self.sigma**2)/a)[:, None, :] * diff
        return (weights[..., None]*comp).sum(1)

    @torch.no_grad()
    def flow(self, z, t, r, steps=256):
        h = (r-t) / steps
        z = z.clone()
        for i in range(steps):
            ti = t + i*h
            k1 = self.velocity(z, ti)
            k2 = self.velocity(z+h*k1/2, ti+h/2)
            k3 = self.velocity(z+h*k2/2, ti+h/2)
            k4 = self.velocity(z+h*k3, ti+h)
            z = z + h*(k1+2*k2+2*k3+k4)/6
        return z


def times(n, strategy, rng, device, diagonal=0.5):
    # Always consume identical random numbers, including unused location draws.
    draws = torch.rand(n, 4, generator=rng, device=device)
    delta, location, mask_u, tau = draws.split(1, dim=1)
    s = {'data': torch.zeros_like(location), 'noise': torch.ones_like(location),
         'center': torch.full_like(location, .5), 'uniform': location}[strategy]
    r = (1-delta)*s
    t = r+delta
    mask = mask_u < diagonal
    return torch.where(mask, tau, r), torch.where(mask, tau, t)


class MeanFlow(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.register_buffer('freq', torch.tensor([1., 2., 4.])*math.pi)
        # Raw time pair plus six sinusoidal features per time variable.
        self.net = nn.Sequential(nn.Linear(16, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, z, r, t):
        ts = torch.cat((t, t-r), dim=1)
        phases = (ts[..., None]*self.freq).flatten(1)
        return self.net(torch.cat((z, ts, phases.sin(), phases.cos()), dim=1))


def objective(model, z, r, t, velocity):
    pred, deriv = jvp(model, (z, r, t), (velocity, torch.zeros_like(r), torch.ones_like(t)))
    target = (velocity-(t-r)*deriv).detach()
    return (pred-target).square().sum(1).mean()


@torch.no_grad()
def generate(model, noise, nfe):
    z = noise.clone()
    for i in range(nfe):
        t = torch.full_like(z[:, :1], 1-i/nfe)
        r = torch.full_like(t, 1-(i+1)/nfe)
        z = z-(t-r)*model(z, r, t)
    return z


def sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def save_checkpoint(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


@torch.no_grad()
def metrics(samples, target, gmm):
    angles = torch.arange(128, device=samples.device)*math.pi/128
    dirs = torch.stack((angles.cos(), angles.sin()))
    a = (samples@dirs).sort(dim=0).values
    b = (target@dirs).sort(dim=0).values
    distances, labels = torch.cdist(samples, gmm.centers).min(dim=1)
    counts = torch.bincount(labels, minlength=8)/len(samples)
    return {'sw2': (a-b).square().mean().sqrt().item(),
            'mode_tv': ((counts-1/8).abs().sum()/2).item(),
            'off_mode': (distances > 3*gmm.sigma).float().mean().item()}


def prepare_reference(out, device, n=4096, grid=11, grid_n=256, steps=256):
    out.mkdir(parents=True, exist_ok=True)
    path = out/'reference.pt'
    spec = dict(n=n, grid=grid, grid_n=grid_n, steps=steps, sigma=.15, radius=2., seed=9217)
    if path.exists():
        ref = torch.load(path, map_location=device, weights_only=False)
        if ref['spec'] != spec:
            raise ValueError('Existing reference configuration differs. Use a new output directory.')
        return ref
    gmm = GMM(device, dtype=torch.float64)
    rng = generator(9217, device)
    noise = torch.randn(n, 2, device=device, dtype=torch.float64, generator=rng)
    target = gmm.sample(n, rng)
    target2 = gmm.sample(n, rng)
    oracle = gmm.flow(noise, 1., 0., steps)
    fine = gmm.flow(noise[:512], 1., 0., steps*2)
    rk_error = (fine-oracle[:512]).square().mean().item()
    if rk_error > 1e-8:
        raise RuntimeError(f'Reference integration not converged: MSE={rk_error}')
    # Integrate all off-diagonal pairs in one batched call, with shared x/epsilon at each t.
    gx = gmm.sample(grid_n, rng)
    ge = torch.randn(grid_n, 2, device=device, dtype=torch.float64, generator=rng)
    pairs = [(ri/(grid-1), ti/(grid-1)) for ti in range(grid) for ri in range(ti+1)]
    rs = torch.tensor([p[0] for p in pairs], device=device, dtype=torch.float64)
    ts = torch.tensor([p[1] for p in pairs], device=device, dtype=torch.float64)
    zs = (1-ts[:, None, None])*gx + ts[:, None, None]*ge
    rf = rs.repeat_interleave(grid_n)[:, None]
    tf = ts.repeat_interleave(grid_n)[:, None]
    zf = zs.flatten(0, 1)
    end = gmm.flow(zf, tf, rf, steps)
    delta = tf-rf
    uref = torch.where(delta > 0, (zf-end)/delta.clamp_min(1e-12), gmm.velocity(zf, tf))
    ref = {'spec': spec, 'noise': noise.float(), 'target': target.float(),
           'oracle': oracle.float(), 'pairs': torch.stack((rs, ts), -1).float(),
           'grid_z': zs.float(), 'grid_u': uref.reshape_as(zs).float(),
           'rk_halfstep_mse': rk_error,
           'data_baseline': metrics(target.float(), target2.float(), GMM(device)),
           'oracle_baseline': metrics(oracle.float(), target.float(), GMM(device))}
    save_checkpoint(path, {k: v.cpu() if torch.is_tensor(v) else v for k, v in ref.items()})
    atomic_json(out/'reference_checks.json', {k:v for k,v in ref.items() if not torch.is_tensor(v)})
    print('REFERENCE', json.dumps(ref['oracle_baseline']), 'RK error', rk_error, flush=True)
    return ref


@torch.no_grad()
def evaluate(model, ref):
    device = ref['noise'].device
    result, samples = {}, {}
    for nfe in (1, 2, 4):
        y = generate(model, ref['noise'], nfe)
        samples[str(nfe)] = y.cpu().numpy()
        result[str(nfe)] = metrics(y, ref['target'], GMM(device))
        result[str(nfe)]['map_mse'] = (y-ref['oracle']).square().mean().item()
    return result, samples


@torch.no_grad()
def domain_error(model, ref):
    z = ref['grid_z']
    r = ref['pairs'][:, 0, None, None].expand(-1, z.shape[1], 1)
    t = ref['pairs'][:, 1, None, None].expand_as(r)
    pred = model(z.flatten(0,1), r.flatten(0,1), t.flatten(0,1)).reshape_as(z)
    err = (pred-ref['grid_u']).square().mean(dim=(1,2))
    return err.cpu().numpy()


def train(args, ref, strategy, seed):
    out = Path(args.out)/f'{strategy}_seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    cfg = {k:v for k,v in vars(args).items() if k not in ('out','seeds','strategies','command')}
    cfg.update(strategy=strategy, seed=seed, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    config_path = out/'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != cfg:
        raise ValueError(f'Configuration/code changed for {out}; use a new output directory.')
    atomic_json(config_path, cfg)
    if (out/'done.json').exists():
        print('SKIP completed', out.name, flush=True)
        return
    device = args.device
    torch.manual_seed(seed)
    model = MeanFlow(args.width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    drng, trng = generator(10000+seed, device), generator(20000+seed, device)
    gmm = GMM(device)
    start, train_seconds, history = 0, 0., []
    cp = out/'last.pt'
    if cp.exists():
        saved = torch.load(cp, map_location=device, weights_only=False)
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        drng.set_state(saved['data_rng'].cpu())
        trng.set_state(saved['time_rng'].cpu())
        start, train_seconds, history = saved['step'], saved['train_seconds'], saved['history']
    if str(device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    losses = []
    sync(device)
    begin = time.perf_counter()
    for step in range(start+1, args.steps+1):
        x = gmm.sample(args.batch, drng)
        noise = torch.randn(args.batch, 2, device=device, generator=drng)
        r, t = times(args.batch, strategy, trng, device, args.diagonal)
        z = (1-t)*x+t*noise
        v = noise-x if args.velocity == 'conditional' else gmm.velocity(z,t)
        opt.zero_grad(set_to_none=True)
        loss = objective(model, z, r, t, v)
        loss.backward()
        opt.step()
        losses.append(loss.detach())
        if step % args.eval_every == 0 or step == args.steps:
            sync(device)
            train_seconds += time.perf_counter()-begin
            avg_loss = torch.stack(losses).mean().item()
            losses.clear()
            if not math.isfinite(avg_loss):
                raise RuntimeError(f'Nonfinite loss in {out.name} at {step}')
            met, samples = evaluate(model, ref)
            row = dict(step=step, train_seconds=train_seconds, loss=avg_loss, metrics=met)
            history.append(row)
            save_checkpoint(cp, dict(model=model.state_dict(), optimizer=opt.state_dict(),
                data_rng=drng.get_state(), time_rng=trng.get_state(), step=step,
                train_seconds=train_seconds, history=history))
            atomic_json(out/'history.json', history)
            print(out.name, step, 'loss', round(avg_loss,4), 'SW2', round(met['1']['sw2'],4),
                  'MSE', round(met['1']['map_mse'],4), 'seconds', round(train_seconds,1), flush=True)
            sync(device)
            begin = time.perf_counter()
    met, samples = evaluate(model, ref)
    np.savez_compressed(out/'evaluation.npz', **{f'samples_{k}':v for k,v in samples.items()},
                        pairs=ref['pairs'].cpu().numpy(), velocity_mse=domain_error(model, ref))
    atomic_json(out/'done.json', dict(metrics=met, train_seconds=train_seconds,
        peak_memory_mb=torch.cuda.max_memory_allocated(device)/2**20 if str(device).startswith('cuda') else 0,
        steps=args.steps, seed=seed, strategy=strategy))


def validate(device):
    torch.manual_seed(42)
    g = GMM(device, torch.float64)
    rng = generator(1,device)
    z = torch.randn(64,2, generator=rng,device=device,dtype=torch.float64)
    assert torch.allclose(g.velocity(z,1.),z,atol=1e-12)
    d = z[:,None]-g.centers
    w = torch.softmax(-d.square().sum(-1)/(2*g.sigma**2),-1)
    assert torch.allclose(g.velocity(z,0.),-z,atol=1e-12)
    # Single Gaussian has an exactly known affine transport between marginals.
    original = g.centers.clone()
    g.centers = g.centers[:1]
    expected = g.centers + g.sigma*z
    assert (g.flow(z,1.,0.,256)-expected).abs().max() < 1e-7
    g.centers = original
    r = torch.full_like(z[:,:1],.2)
    t = torch.full_like(r,.7)
    v = z*.3
    fn = lambda x,a,b: x.square()+3*a+5*b.square()
    _, derivative = jvp(fn,(z,r,t),(v,torch.zeros_like(r),torch.ones_like(t)))
    assert torch.allclose(derivative,2*z*v+10*t)
    model = MeanFlow(32).to(device).double()
    exact_fm = (model(z,t,t)-v).square().sum(1).mean()
    assert torch.allclose(objective(model,z,t,t,v),exact_fm)
    # Real network directional finite difference, including (t,t-r) encoding.
    _, ad = jvp(model,(z,r,t),(v,torch.zeros_like(r),torch.ones_like(t)))
    h = 1e-5
    fd = (model(z+h*v,r,t+h)-model(z-h*v,r,t-h))/(2*h)
    assert torch.allclose(ad,fd,atol=1e-7,rtol=1e-5)
    pairs = [times(1024,s,generator(19,device),device) for s in STRATEGIES]
    for a,b in pairs:
        assert ((a>=0)&(b<=1)&(a<=b)).all()
        assert torch.allclose(b-a,pairs[0][1]-pairs[0][0],atol=1e-7)
        assert torch.equal(a==b,pairs[0][0]==pairs[0][1])
    for a,b in pairs[1:]:
        mask = a==b
        assert torch.equal(a[mask],pairs[0][0][mask])
    # Stop-gradient target must produce no second-order path.
    loss = objective(model,z,r,t,v)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print('PASS: Gaussian transport, endpoints, JVP, FM limit, paired samplers, gradients',flush=True)


def summarize(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    out = Path(out)
    runs = sorted(out.glob('*_seed*/done.json'))
    if not runs:
        raise ValueError('No completed runs')
    records = [json.loads(p.read_text()) for p in runs]
    rows = []
    for rec in records:
        for nfe, met in rec['metrics'].items():
            rows.append(dict(strategy=rec['strategy'],seed=rec['seed'],nfe=int(nfe),
                             train_seconds=rec['train_seconds'],**met))
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {}
    for strategy in STRATEGIES:
        rr = [r for r in rows if r['strategy']==strategy and r['nfe']==1]
        if rr:
            summary[strategy] = {key: {'mean':float(np.mean([r[key] for r in rr])),
                'std':float(np.std([r[key] for r in rr],ddof=1)) if len(rr)>1 else None}
                for key in ('sw2','map_mse','mode_tv','off_mode','train_seconds')}
    paired = {}
    baseline={r['seed']:r for r in rows if r['strategy']=='uniform' and r['nfe']==1}
    for s in STRATEGIES[:-1]:
        paired[s]={k:[{'seed':r['seed'],'difference':r[k]-baseline[r['seed']][k]}
                     for r in rows if r['strategy']==s and r['nfe']==1 and r['seed'] in baseline]
                   for k in ('sw2','map_mse')}
    atomic_json(out/'summary.json',dict(one_step=summary,paired_minus_uniform=paired))
    ref=torch.load(out/'reference.pt',map_location='cpu',weights_only=False)
    fig,axes=plt.subplots(1,5,figsize=(15,3.2),sharex=True,sharey=True)
    real=ref['target'].numpy()
    axes[0].scatter(*real[:3000].T,s=1,alpha=.4);axes[0].set_title('True GMM')
    for ax,s in zip(axes[1:],STRATEGIES):
        found=list(out.glob(f'{s}_seed*/evaluation.npz'))
        if found:
            p=sorted(found)[0]
            y=np.load(p)['samples_1'];ax.scatter(*y[:3000].T,s=1,alpha=.4)
            ax.set_title(f'{s} ({p.parent.name.split("_")[-1]})')
        ax.set(xlim=(-3,3),ylim=(-3,3),aspect='equal',xlabel='x1')
    axes[0].set(ylabel='x2',aspect='equal');fig.suptitle('One-step samples: first available seed')
    fig.tight_layout();fig.savefig(out/'samples.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(13,7),layout='constrained')
    errors=[]
    for s in STRATEGIES:
        files=list(out.glob(f'{s}_seed*/evaluation.npz'))
        errors.append(np.mean([np.load(p)['velocity_mse'] for p in files],axis=0) if files else None)
    pairs=ref['pairs'].numpy();d=pairs[:,1]-pairs[:,0]
    for row in range(2):
        vals=[e if row==0 else e*d*d for e in errors if e is not None]
        positives=np.concatenate(vals);positives=positives[positives>0]
        norm=LogNorm(max(positives.min(),1e-7),max(positives.max(),1e-6))
        for ax,s,e in zip(axes[row],STRATEGIES,errors):
            if e is None:continue
            val=e if row==0 else e*d*d
            pts=ax.scatter(pairs[:,0],pairs[:,1],c=np.maximum(val,1e-12),cmap='viridis',norm=norm,s=85,marker='s')
            if s=='data':ax.plot([0,0],[0,1],'r--',lw=1)
            elif s=='noise':ax.plot([0,1],[1,1],'r--',lw=1)
            elif s=='center':ax.plot([0,.5],[1,.5],'r--',lw=1)
            else:ax.plot([0,0,1,0],[0,1,1,0],'r--',lw=1)
            ax.plot([0,1],[0,1],color='gray',ls=':',lw=1)
            ax.scatter([0],[1],marker='*',s=100,color='orange',edgecolors='black',zorder=5)
            ax.set(xlabel='r',ylabel='t',title=s,aspect='equal',xlim=(-.07,1.07),ylim=(-.07,1.07))
        fig.colorbar(pts,ax=axes[row].tolist(),label='Velocity MSE' if row==0 else 'Displacement MSE')
    fig.suptitle('Time-pair errors: mean across seeds; red = off-diagonal training support')
    fig.savefig(out/'domain_errors.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for s in STRATEGIES:
        for i,p in enumerate(sorted(out.glob(f'{s}_seed*/history.json'))):
            h=json.loads(p.read_text())
            axes[0].plot([v['step'] for v in h],[v['metrics']['1']['sw2'] for v in h],label=s if i==0 else None,alpha=.65)
            axes[1].plot([v['train_seconds'] for v in h],[v['metrics']['1']['map_mse'] for v in h],label=s if i==0 else None,alpha=.65)
    axes[0].set(xlabel='Training steps',ylabel='One-step SW2');axes[1].set(xlabel='Training seconds (evaluation excluded)',ylabel='One-step map MSE')
    for ax in axes:ax.legend();ax.set_yscale('log');ax.grid(alpha=.2)
    fig.savefig(out/'convergence.png',dpi=180);plt.close(fig)
    print(json.dumps(summary,indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['validate','run','summarize'])
    p.add_argument('--out',default='runs/pilot_v1')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--diagonal',type=float,default=.5)
    p.add_argument('--velocity',choices=['conditional','marginal'],default='conditional')
    p.add_argument('--eval-every',type=int,default=1000)
    p.add_argument('--eval-n',type=int,default=4096)
    p.add_argument('--grid',type=int,default=11)
    p.add_argument('--grid-n',type=int,default=256)
    p.add_argument('--oracle-steps',type=int,default=256)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--strategies',nargs='+',choices=STRATEGIES,default=list(STRATEGIES))
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    if args.command=='validate':return validate(args.device)
    if args.command=='summarize':return summarize(args.out)
    if args.steps<1 or args.batch<1 or args.grid<2 or not 0<=args.diagonal<=1:
        p.error('Invalid experiment parameters')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    env=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(args.device) if args.device.startswith('cuda') else 'CPU',
             source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    atomic_json(out/'environment.json',env)
    ref=prepare_reference(out,args.device,args.eval_n,args.grid,args.grid_n,args.oracle_steps)
    for seed in args.seeds:
        for strategy in args.strategies:train(args,ref,strategy,seed)
    summarize(out)


if __name__=='__main__':main()

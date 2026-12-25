"""Paired EMD/LMD training on the existing eight-mode GMM."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import jvp

import toy


STRATEGIES = ('data', 'beta_left', 'uniform', 'beta_right', 'noise')
IDENTITIES = ('EMD', 'LMD')
ROOT = Path('runs/identity_sampling_v1')
REFERENCE = Path('runs/pilot_v1/reference.pt')
BLOCK = 25


def times(draws, strategy):
    length, location, mask, tau = draws.split(1, dim=-1)
    if strategy == 'data':
        r, t = torch.zeros_like(length), length
    elif strategy == 'noise':
        r, t = 1-length, torch.ones_like(length)
    else:
        if strategy in ('beta_left', 'beta_right'):
            right = (1-location).pow(0.2)
            location = 1-right if strategy == 'beta_left' else right
        r = (1-length)*location
        t = r+length
    return torch.where(mask < 0.5, tau, r), torch.where(mask < 0.5, tau, t)


def residual(model, gmm, identity, z, r, t):
    delta = t-r
    if identity == 'EMD':
        v = gmm.velocity(z, t)
        u, tangent = jvp(model, (z,r,t), (v, torch.zeros_like(r), torch.ones_like(t)))
        return u + delta*tangent - v
    if identity != 'LMD':
        raise ValueError(identity)
    u, tangent = jvp(model, (z,r,t), (torch.zeros_like(z), torch.ones_like(r), torch.zeros_like(t)))
    return u - delta*tangent - gmm.velocity(z-delta*u, r)


def reference(path, device):
    ref = torch.load(path, map_location=device, weights_only=False)
    assert ref['spec'] == dict(n=4096, grid=11, grid_n=256, steps=256,
                               sigma=.15, radius=2., seed=9217)
    assert ref['rk_halfstep_mse'] < 1e-8
    return ref


@torch.no_grad()
def evaluate(model, gmm, ref):
    pred = toy.generate(model, ref['noise'], 1)
    mse = (pred-ref['oracle']).square().sum(-1).mean().item()
    return dict(map_mse=mse, map_mse_per_coordinate=mse/2,
                **toy.metrics(pred, ref['target'], gmm)), pred


@torch.no_grad()
def domain(model, gmm, ref):
    pairs, z = ref['pairs'], ref['grid_z']
    r, t = [col[:, None, None].expand(-1,z.shape[1],1) for col in pairs.T]
    args = (z.flatten(0,1), r.flatten(0,1), t.flatten(0,1))
    # Both maps start at the same point, so start-point terms cancel.
    diff = (t-r)*(model(*args).reshape_as(z)-ref['grid_u'])
    out = {'map_error': diff.square().sum(-1).mean(1)}
    for ident in IDENTITIES:
        err = residual(model, gmm, ident, *args).reshape_as(z)
        out[ident] = err.square().sum(-1).mean(1)
    assert all(torch.isfinite(v).all() for v in out.values())
    return {k:v.cpu().numpy() for k,v in out.items()}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(out, ident, strategy, seed, ref, protocol, *, steps=10000, every=1000,
        batch=1024, stop=None):
    out.mkdir(exist_ok=True, parents=True)
    cfg = dict(protocol, identity=ident, strategy=strategy, seed=seed, steps=steps,
               eval_every=every, batch=batch)
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text()) == cfg
    toy.atomic_json(out/'config.json', cfg)
    if (out/'done.json').exists():
        return
    device = ref['noise'].device
    torch.manual_seed(seed)
    model = toy.MeanFlow(128).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, fused=True, capturable=True)
    gmm = toy.GMM(device)
    dr, tr = toy.generator(10000+seed, device), toy.generator(20000+seed, device)
    history, seconds, wall, completed = [], 0., 0., 0
    cp = out/'last.pt'
    if cp.exists():
        state = torch.load(cp, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        dr.set_state(state['dr'].cpu())
        tr.set_state(state['tr'].cpu())
        extra.set_state(state['wr'].cpu())
        torch.set_rng_state(state['cpu'].cpu());torch.cuda.set_rng_state(state['cuda'].cpu())
        completed, history, seconds, wall = [state[k] for k in ('step','history','seconds','wall')]
    static = torch.empty(batch,4,device=device)
    graph = None
    def update():
        opt.zero_grad(set_to_none=True)
        z, r, t = static.split((2,1,1), dim=1)
        loss = residual(model, gmm, ident, z, r, t).square().mean()
        loss.backward()
        opt.step()
        return loss.detach()

    first = completed
    end = steps if stop is None else stop
    assert completed % BLOCK == end % BLOCK == every % BLOCK == 0
    torch.cuda.synchronize()
    start = tick = time.perf_counter()
    losses = torch.zeros((), device=device)
    for base in range(completed, end, BLOCK):
        n = BLOCK*batch
        x = gmm.sample(n,dr)
        eps = torch.randn(n,2,device=device,generator=dr)
        r,t = times(torch.rand(n,4,device=device,generator=tr),strategy)
        inputs = torch.cat(((1-t)*x+t*eps,r,t),dim=1).reshape(BLOCK,batch,4)
        for i in range(BLOCK):
            step = base+i+1
            static.copy_(inputs[i])
            if step-first <= 3:
                current = update()
            else:
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        captured_loss = update()
                graph.replay()
                current = captured_loss
            losses.add_(current)
        if step % every == 0:
            torch.cuda.synchronize()
            seconds += time.perf_counter()-tick
            assert all(torch.isfinite(p.grad).all() for p in model.parameters())
            assert all(v["step"].item()==step for v in opt.state.values())
            metrics, samples = evaluate(model,gmm,ref)
            loss = losses.item()/every
            if not all(math.isfinite(v) for v in (loss,*metrics.values())):
                raise FloatingPointError((out,step,loss,metrics))
            history.append(dict(step=step,loss=loss,train_seconds=seconds,**metrics))
            elapsed = wall+time.perf_counter()-start
            toy.save_checkpoint(cp,dict(model=model.state_dict(),optimizer=opt.state_dict(),
                wr=extra.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),dr=dr.get_state(),tr=tr.get_state(),step=step,history=history,seconds=seconds,wall=elapsed))
            toy.atomic_json(out/'history.json',history)
            print(out.name,step,metrics['map_mse'],flush=True)
            losses.zero_()
            torch.cuda.synchronize()
            tick = time.perf_counter()
    if end == steps:
        metrics,samples = evaluate(model,gmm,ref)
        np.savez_compressed(out/'evaluation.npz', samples=samples.cpu().numpy(),
                            pairs=ref['pairs'].cpu().numpy(), **domain(model,gmm,ref))
        toy.atomic_json(out/'done.json',dict(**metrics,train_seconds=seconds,
                wall_seconds=wall+time.perf_counter()-start,steps=steps,seed=seed,
                identity=ident,strategy=strategy))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--worker',type=int,choices=(0,1),required=True)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--reference',type=Path,default=REFERENCE)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device('cuda:0')
    ref=reference(a.reference,device)
    protocol=dict(width=128, lr=.0003, diagonal=.5, precision='fp32', adam='fused',
        loss='mean over samples and coordinates', block=BLOCK, torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(device), source=digest(__file__),toy_source=digest(toy.__file__),
        reference_sha256=digest(a.reference))
    # Give each card both objectives and all samplers, with four independent seeds each.
    for seed in range(a.worker,8,2):
        for strategy in STRATEGIES:
            for ident in IDENTITIES:
                run(a.root/f'{ident}_{strategy}_seed{seed}',ident,strategy,seed,ref,protocol)


if __name__ == '__main__':
    main()

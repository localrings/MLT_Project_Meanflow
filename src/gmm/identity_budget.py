"""Continue the frozen identity_sampling_v1 trainer in an independent result tree."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import fcntl

import torch

import identity_sampling as original
import toy


ROOT = Path('runs/identity_sampling_budget_50k')
JOBS = [(i, s, k) for k in range(8) for s in original.STRATEGIES for i in original.IDENTITIES]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def job_name(identity, strategy, seed):
    return f'{identity}_{strategy}_seed{seed}'


def check_state(cp, step):
    assert cp['step'] == step
    optimizer = cp['optimizer']
    group, = optimizer['param_groups']
    assert group['lr'] == 3e-4 and group['betas'] == (.9, .999) and group['eps'] == 1e-8
    assert group['weight_decay'] == 0 and group['fused'] and group['capturable']
    assert len(optimizer['state']) == len(group['params']) == 8
    for state in optimizer['state'].values():
        assert state['step'].item() == step
        for key in ('exp_avg','exp_avg_sq'):
            assert torch.isfinite(state[key]).all()
    assert [x['step'] for x in cp['history']] == list(range(1000,step+1,1000))
    assert all(torch.isfinite(v).all() for v in cp['model'].values())
    assert all(cp[k].dtype == torch.uint8 and cp[k].numel()>0 for k in ('dr','tr'))


def preflight():
    ref = original.reference(original.REFERENCE,'cpu')
    ref_hash = original.digest(original.REFERENCE)
    manifest, paired = {}, {}
    model = toy.MeanFlow()
    for identity,strategy,seed in JOBS:
        name = job_name(identity,strategy,seed)
        src = original.ROOT/name
        cfg = read(src/'config.json')
        assert (cfg['identity'],cfg['strategy'],cfg['seed']) == (identity,strategy,seed)
        assert (cfg['steps'],cfg['batch'],cfg['eval_every'],cfg['width'],cfg['block']) == (10000,1024,1000,128,25)
        assert cfg['source']==original.digest(original.__file__) and cfg['toy_source']==original.digest(toy.__file__)
        assert cfg['reference_sha256']==ref_hash and cfg['torch']==str(torch.__version__)
        assert cfg['lr']==.0003 and cfg['diagonal']==.5 and cfg['precision']=='fp32'
        cp = torch.load(src/'last.pt',map_location='cpu',weights_only=False)
        check_state(cp,10000)
        assert cp['history'] == read(src/'history.json')
        model.load_state_dict(cp['model'])
        mse = (toy.generate(model,ref['noise'],1)-ref['oracle']).square().mean().item()
        assert abs(mse-cp['history'][-1]['map_mse_per_coordinate']) < 2e-5
        for key in ('dr','tr'):
            if (seed,key) in paired: assert torch.equal(cp[key],paired[seed,key])
            paired[seed,key] = cp[key]
        manifest[name] = original.digest(src/'last.pt')
    assert len(manifest)==80
    audit=dict(checkpoint_hashes=manifest, step=10000, paired_seeds=8,reference_sha256=ref_hash,
               native_trainer_sha256=original.digest(original.__file__))
    if (ROOT/'preflight.json').exists(): assert audit == read(ROOT/'preflight.json')
    toy.atomic_json(ROOT/'preflight.json',audit)
    print('Validated 80 parent models, Adam states, recorded histories and paired RNG states.',flush=True)


def worker(number):
    ref = original.reference(original.REFERENCE,'cuda:0')
    hashes = read(ROOT/'preflight.json')['checkpoint_hashes']
    for ident,strategy,seed in JOBS:
        if seed%2 != number: continue
        name=job_name(ident,strategy,seed)
        src, dest=original.ROOT/name,ROOT/name
        dest.mkdir(exist_ok=True)
        parent_hash=hashes[name]
        assert original.digest(src/'last.pt')==parent_hash
        checkpoint=dest/'last.pt'
        if not checkpoint.exists():
            temp=dest/'parent.tmp'
            shutil.copyfile(src/'last.pt',temp)
            assert original.digest(temp)==parent_hash
            temp.replace(checkpoint)
        cfg=read(src/'config.json')
        assert cfg['gpu']==torch.cuda.get_device_name(0)
        cfg.update(parent_checkpoint_sha256=parent_hash,branch_step=10000)
        original.run(dest,ident,strategy,seed,ref,cfg,steps=50000)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,choices=(0,1))
    a=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    if a.worker is not None:
        worker(a.worker)
        return
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/'study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        preflight()
        start=time.perf_counter()
        procs=[]
        for i in range(2):
            with (ROOT/f'worker{i}_native.log').open('a') as log:
                procs.append(subprocess.Popen([sys.executable,'-u',__file__,'--worker',str(i)],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i)),stdout=log,stderr=subprocess.STDOUT))
        codes=[p.wait() for p in procs]
        if any(codes): raise RuntimeError(codes)
        toy.atomic_json(ROOT/'execution.json',dict(exit_codes=codes,worker_wall_seconds=time.perf_counter()-start))


if __name__=='__main__':
    main()

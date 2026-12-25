"""Create a clean experiment workspace and run one stage on one selected GPU."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
TEACHER = 'https://drive.usercontent.google.com/download?id=10aPF5KC30SjVwr6rOnNosStpSGXnELXn&export=download&confirm=t'
INCEPTION = 'https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def init(work):
    import torch
    import numpy as np
    if work == ROOT or ROOT in work.parents:
        raise ValueError("Choose a new output directory outside the checkout")
    work.mkdir(parents=True, exist_ok=False)
    for p in (SRC/'gmm').glob('*.py'):
        shutil.copyfile(p,work/p.name)
    dest=work/'cifar10'
    shutil.copytree(SRC/'cifar10',dest,ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('experiment','precision_profile','evaluation','setup_model'):
        shutil.copyfile(dest/f'{name}.py',dest/'beta5k'/f'{name}.py')
    for sub in ('results','beta5k/results','budget10k/results','domain5k/results'):
        (dest/sub).mkdir(exist_ok=True)
    for b in ('5k','10k'):
        (dest/'diagnostics'/b).rename(dest/'results'/('cifar10_diagnostics_'+b))
    for sub in ('assets','runs/pilot_v1','runs/identity_sampling_v1','runs/boundary_coverage_v1','runs/identity_sampling_budget_50k'):
        (work/sub).mkdir(parents=True,exist_ok=True)
    ref=json.loads((ROOT/'configs/reference.json').read_text())
    with np.load(ROOT/'data/reference.npz',allow_pickle=False) as data:
        ref.update({k:torch.from_numpy(data[k]) for k in data.files})
    torch.save(ref,work/'runs/pilot_v1/reference.pt')
    with np.load(ROOT/'data/cifar10_reference.npz',allow_pickle=False) as data:
        image_ref={k:torch.from_numpy(data[k]) for k in ('noise','oracle')}
        image_ref['steps']=int(data['steps'])
    torch.save(image_ref,work/'assets/reference_5k_128.pt')
    (work/'snapshot.json').write_text(json.dumps({str(p.relative_to(work)):sha(p) for p in work.rglob('*.py')},indent=2))
    print('Prepared',work)


def fetch(work):
    from torchvision.datasets import CIFAR10
    folder=work/'cifar10'
    repo=folder/'RectifiedFlow'
    revision=json.loads((ROOT/'configs/protocol.json').read_text())['revision']
    if not repo.exists():
        subprocess.run(['git','clone','--no-checkout','https://github.com/gnobitab/RectifiedFlow.git',str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'checkout','--detach',revision],check=True)
    subprocess.run([sys.executable,'setup_model.py'],cwd=folder,check=True)
    for name,info in json.loads((ROOT/'configs/assets.json').read_text()).items():
        target=work/'assets'/name
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():
            tmp=target.with_suffix('.partial')
            url=TEACHER if name=='teacher.pth' else INCEPTION
            subprocess.run(['curl','-fL','--retry','3','--connect-timeout','30','-o',str(tmp),url],check=True)
            if sha(tmp)!=info['sha256']:
                raise ValueError('Download checksum mismatch for '+name)
            tmp.replace(target)
        if sha(target)!=info['sha256']:
            raise ValueError('Unexpected weights: '+name)
        print('Verified',name)
    assert len(CIFAR10(str(work/'assets/data'),train=True,download=True))==50000


def stage(work,cmd):
    def run(folder,*args,cpu=False):
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
                 MPLBACKEND='Agg',TORCH_HOME=str(work/'assets/torch-cache'))
        env.pop('PYTHONPATH',None)
        if cpu:
            env['CUDA_VISIBLE_DEVICES']=''
        print(folder,*args,flush=True)
        subprocess.run([sys.executable,'-B',*args],cwd=work/folder,env=env,check=True)

    def workers(folder,*args):
        for i in ('0','1'):
            run(folder,*args,i)

    c=Path('cifar10')
    if cmd=='gmm10':
        run('.','check_identity_sampling.py')
        workers('.','identity_sampling.py','--worker')
        run('.','analyze_identity_sampling.py',cpu=True)
    elif cmd=='gmm50':
        run('.','-c','import identity_budget as b; b.preflight()',cpu=True)
        workers('.','identity_budget.py','--worker')
        run('.','analyze_identity_budget.py',cpu=True)
    elif cmd=='intervention':
        workers('.','boundary_coverage.py','worker','--worker')
        run('.','boundary_coverage.py','report',cpu=True)
    elif cmd in ('preflight','cifar5'):
        for i in ('EMD','LMD'):
            if not (work/c/f'results/profile_5k_{i}.json').exists():
                run(c,'precision_profile.py',i)
        run(c,'experiment.py','prepare')
        if cmd=='cifar5':
            workers(c,'experiment.py','worker','--gpu')
            run(c,'budget5k_report.py',cpu=True)
    elif cmd=='beta5':
        b=c/'beta5k'
        run(b,'beta_run.py','prepare',cpu=True)
        workers(b,'experiment.py','worker','--gpu')
        run(b,'beta_run.py','report',cpu=True)
    elif cmd=='cifar10':
        b=c/'budget10k'
        run(b,'continue_run.py','audit',cpu=True)
        workers(b,'continue_run.py','worker')
        run(b,'continue_run.py','report',cpu=True)
    elif cmd in ('eval5','eval10'):
        first=c/'results/cifar10_diagnostics_5k'
        path=first if cmd=='eval5' else c/'results/cifar10_diagnostics_10k'
        if cmd=='eval5':
            if not (work/c/'domain5k/results/reference.json').exists():
                run(c/'domain5k','evaluate_grid.py','prepare')
        else:
            for file in ('teacher_audit.json','teacher_samples.png','teacher_5000.pt','teacher_features.npy','teacher_stats.npz','grid.pt','integral_path.pt'):
                target=work/path/file
                if not target.exists():
                    target.symlink_to((work/first/file).resolve(strict=True))
        run(path,'diagnose.py','audit',cpu=True)
        run(path,'diagnose.py','gpu_smoke')
        if cmd=='eval5' and not (work/path/'teacher_audit.json').exists():
            run(path,'diagnose.py','teacher')
        workers(path,'diagnose.py','worker','--index')
        run(path,'report.py',cpu=True)
        if cmd=='eval10':
            run(path,'compare_budgets.py',cpu=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('init','fetch','gmm10','gmm50','intervention','preflight','cifar5','beta5','cifar10','eval5','eval10'))
    p.add_argument('work',type=Path)
    p.add_argument('--gpu',help='One physical GPU ordinal or UUID')
    a=p.parse_args()
    work=a.work.expanduser().resolve()
    if a.stage in ('init','fetch'):
        os.environ['CUDA_VISIBLE_DEVICES']=''
    elif not a.gpu or ',' in a.gpu:
        p.error('supply --gpu with one GPU identifier')
    else:
        os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
    if a.stage=='init':
        init(work)
    else:
        if not (work/'snapshot.json').is_file():
            p.error('initialize the output directory first')
        with (work/'.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if a.stage=='fetch':
                fetch(work)
            else:
                stage(work,a.stage)

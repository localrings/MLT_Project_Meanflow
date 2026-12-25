"""Official 1-RF velocity, interval-conditioned student and paired CIFAR batches."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torchvision.datasets import CIFAR10

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
sys.path.insert(0,str(PROJECT/'adapted'))
from configs.rectified_flow.cifar10_rf_gaussian_ddpmpp import get_config
from models.ncsnpp import NCSNpp

OUT=HERE/'results'
VOLUME=PROJECT.parent/'assets'
BIG=VOLUME
os.environ['TORCH_HOME']=str(BIG/'torch-cache')
DATA=BIG/'data'
NSTEP=5000
BATCH=128
JOBS=[(i,s,k) for k in range(3) for s in ('beta_left','beta_right') for i in ('EMD','LMD')]

def dump(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(p)

def save(p,obj):
    assert VOLUME.is_dir() and os.access(VOLUME,os.W_OK)
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.partial')
    torch.save(obj,tmp)
    tmp.replace(p)

def read(p):
    return json.loads(p.read_text())

def sha(p):
    digest=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):digest.update(chunk)
    return digest.hexdigest()

def clock():
    torch.cuda.synchronize()
    return time.perf_counter()

def setup():
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False

def images(train=True):
    ds=CIFAR10(str(DATA),train=train,download=False)
    return torch.from_numpy(ds.data).permute(0,3,1,2).contiguous()

def normalize(x):
    return x.cuda().float()/127.5-1

def load_teacher():
    cfg=get_config()
    assert cfg.model.embedding_type=='positional' and cfg.data.centered and not cfg.model.fir and not cfg.model.scale_by_sigma
    net=NCSNpp(cfg)
    allowed=[np.core.multiarray.scalar,np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),type(np.dtype('int64'))]
    with torch.serialization.safe_globals(allowed):
        weights=torch.load(BIG/'teacher.pth',map_location='cpu',weights_only=True)
    net.load_state_dict({k.removeprefix('module.'):v for k,v in weights['model'].items()},strict=True)
    params=[p for p in net.parameters() if p.requires_grad]
    ema=weights['ema']['shadow_params']
    assert len(ema)==len(params)
    with torch.no_grad():
        for p,v in zip(params,ema):
            assert p.shape==v.shape
            p.copy_(v)
    return net.eval().requires_grad_(False).cuda()

def velocity(net,z,t):
    return -net(z,999*(1-t))

class Student(nn.Module):
    def __init__(self,teacher,seed):
        super().__init__()
        torch.manual_seed(seed)
        self.net=copy.deepcopy(teacher).requires_grad_(True)
        self.interval=nn.Linear(4,4*self.net.nf,bias=False).cuda()
        nn.init.zeros_(self.interval.weight)
        self.eval()  # deterministic velocity field; gradients remain on

    def forward(self,z,r,t):
        d=t-r
        feat=torch.stack((d,d.square(),(math.pi*d).sin(),(2*math.pi*d).sin()),dim=1)
        return -self.net(z,999*(1-t),self.interval(feat))

def wide(x):
    return x[:,None,None,None]

def residual(st,teacher,z,r,t,ident):
    delta=wide(t-r)
    if ident=='EMD':
        v=velocity(teacher,z,t)
        u,du=torch.func.jvp(st,(z,r,t),(v,torch.zeros_like(r),torch.ones_like(t)))
        return u+delta*du-v
    assert ident=='LMD'
    u,du=torch.func.jvp(st,(z,r,t),(torch.zeros_like(z),torch.ones_like(r),torch.zeros_like(t)))
    return u-delta*du-velocity(teacher,z-delta*u,r)

def rng(seed):
    return torch.Generator().manual_seed(seed)

def beta_location(location, sampler):
    if sampler not in ('beta_left', 'beta_right'):
        raise ValueError(sampler)
    right = (1 - location).pow(0.2)
    return 1 - right if sampler == 'beta_left' else right


def draw(data,gen,s,n):
    idx=torch.randint(len(data),(n,),generator=gen)
    flip=torch.rand(n,generator=gen)<.5
    x=normalize(data[idx])
    x=torch.where(wide(flip.cuda()),x.flip([-1]),x)
    eps=torch.randn(x.shape,generator=gen).cuda()
    length,loc,mask,tau=torch.rand(4,n,generator=gen).cuda()
    if s=='data':r,t=torch.zeros_like(length),length
    elif s=='noise':r,t=1-length,torch.ones_like(length)
    else:
        r=(1-length)*beta_location(loc,s);t=r+length
    r,t=torch.where(mask<.5,tau,r),torch.where(mask<.5,tau,t)
    return (1-wide(t))*x+wide(t)*eps,r,t

"""Common deterministic ODE references, FID and flow-map diagnostics."""
import numpy as np
import torch
from pytorch_fid.inception import InceptionV3
from torchvision.utils import save_image

from core import BIG,OUT,clock,dump,images,normalize,read,residual,rng,save,velocity,wide

CHUNK=16
PAIRS=[(i/4,j/4) for j in range(5) for i in range(j+1)]

@torch.no_grad()
def integrate(net,z,t,r,steps,method='rk4'):
    a=torch.full_like(z[:,0,0,0],t)
    h=(r-t)/steps
    if h==0:return z
    for _ in range(steps):
        k=velocity(net,z,a)
        if method=='euler':z=z+h*k
        else:
            b=velocity(net,z+h*k/2,a+h/2)
            c=velocity(net,z+h*b/2,a+h/2)
            d=velocity(net,z+h*c,a+h)
            z=z+h*(k+2*b+2*c+d)/6
        a=a+h
    return z

@torch.no_grad()
def sample(st,z,steps):
    for k in range(steps):
        t=torch.full_like(z[:,0,0,0],1-k/steps)
        r=torch.full_like(t,1-(k+1)/steps)
        z=z-wide(t-r)*st(z,r,t)
    return z

def feature_net():
    return InceptionV3([3]).eval().requires_grad_(False).cuda()

@torch.no_grad()
def features(inc,x):
    # Quantize real and generated images identically for FID only.
    rgb=((x+1)*127.5).round().clamp(0,255)/255
    return inc(rgb)[0].flatten(1).cpu().numpy()

def moments(x):
    x=np.asarray(x,np.float64)
    return x.mean(0),np.cov(x,rowvar=False)

def real_stats():
    with np.load(BIG/'real_stats.npz') as f:return dict(f)

def frechet(real,mu,cov):
    middle=real['sqrt_cov']@cov@real['sqrt_cov']
    eig=np.linalg.eigvalsh((middle+middle.T)/2)
    return float(max(0.,np.square(real['mu']-mu).sum()+real['trace']+np.trace(cov)-2*np.sqrt(np.maximum(0,eig)).sum()))

def noise_stream(n):
    gen=rng(9217)
    for k in range(0,n,CHUNK):
        yield torch.randn(min(CHUNK,n-k),3,32,32,generator=gen).cuda()

def reference():
    return torch.load(BIG/'reference_5k_128.pt',map_location='cpu',weights_only=True)

@torch.no_grad()
def prepare(net):
    if (BIG/'reference_5k_128.pt').exists():return
    z=next(noise_stream(16))
    steps=32
    coarse=integrate(net,z,1,0,steps)
    while steps<512:
        steps*=2
        fine=integrate(net,z,1,0,steps)
        error=(fine-coarse).square().mean().item()
        if error<1e-5: break
        coarse=fine
    if not np.isfinite(error) or error>=1e-5:raise RuntimeError(f'Unconverged RK4 reference: {error}')
    assert fine.isfinite().all() and fine.std()>.05
    OUT.mkdir(exist_ok=True)
    save_image(((fine+1)/2).clamp(0,1),OUT/'teacher_check.png',nrow=4)
    dump(OUT/'ode_check.json',dict(steps=steps,nfe=steps*4,refinement_mse=error,n=16))
    zz=[]; yy=[]
    for z in noise_stream(128):
        zz.append(z.cpu()); yy.append(integrate(net,z,1,0,steps).cpu())
    save(BIG/'reference_5k_128.pt',dict(steps=steps,noise=torch.cat(zz),oracle=torch.cat(yy)))

@torch.no_grad()
def prepare_fid(inc):
    if (BIG/'real_stats.npz').exists():return
    data=images()
    mu,cov=moments(np.concatenate([features(inc,normalize(v)) for v in data.split(64)]))
    eig,U=np.linalg.eigh(cov)
    sqrt_cov=(U*np.sqrt(np.maximum(eig,0)))@U.T
    np.savez(BIG/'real_stats.tmp.npz',mu=mu,sqrt_cov=sqrt_cov,trace=np.trace(cov))
    (BIG/'real_stats.tmp.npz').replace(BIG/'real_stats.npz')
    assert frechet(real_stats(),mu,cov)<1e-3

@torch.no_grad()
def map_mse(st,ref,nfe=1):
    y=torch.cat([sample(st,z.cuda(),nfe).cpu() for z in ref['noise'].split(CHUNK)])
    return (y-ref['oracle']).square().mean().item()

@torch.no_grad()
def quality(fn,inc,real,ref,n,nfe,figure=None):
    scores=[]; sqsum=0.; count=0; seconds=0.
    for z in noise_stream(n):
        start=clock()
        y=fn(z)
        seconds+=clock()-start
        if count<len(ref['oracle']):
            end=min(count+len(z),len(ref['oracle']))
            sqsum+=(y[:end-count].cpu()-ref['oracle'][count:end]).double().square().sum().item()
        if not count and figure:save_image(((y+1)/2).clamp(0,1),figure,nrow=4)
        scores.append(features(inc,y))
        count+=len(z)
    mu,cov=moments(np.concatenate(scores))
    return dict(fid=frechet(real,mu,cov),fid_n=count,nfe=nfe,
                map_mse=sqsum/(min(len(ref['oracle']),count)*3072),seconds=seconds,ms_per_image=1e3*seconds/count)

@torch.no_grad()
def domain(st,teacher,ref):
    out=[]
    for (r,t),(src,dst) in zip(PAIRS,ref['grid']):
        sums=np.zeros(3)
        for z,y in zip(src.split(2),dst.split(2)):
            z=z.cuda();rr=torch.full_like(z[:,0,0,0],r);tt=torch.full_like(rr,t)
            pred=z-(t-r)*st(z,rr,tt)
            values=[(pred-y.cuda()).square().mean()]
            values.extend(residual(st,teacher,z,rr,tt,i).square().mean() for i in ('EMD','LMD'))
            sums+=np.asarray([v.item() for v in values])*len(z)
        out.append(dict(r=r,t=t,**dict(zip(('map_mse','EMD','LMD'),sums/len(src)))))
    return out

def baselines(teacher,inc,ref,real):
    records=[]
    for method,steps in [('euler',n) for n in (1,2,4,8,16,32)]+[('rk4',n) for n in (1,2,4,8)]+[('reference',ref['steps'])]:
        file=OUT/f'baseline_{method}_{steps}.json'
        if not file.exists():
            record=quality(lambda z:integrate(teacher,z,1,0,steps,'euler' if method=='euler' else 'rk4'),
                inc,real,ref,50000,steps if method=='euler' else steps*4,
                OUT/'teacher_images.png' if method=='reference' else None)
            dump(file,dict(record,method=method,steps=steps))
        records.append(read(file))
    dump(OUT/'baselines.json',records)

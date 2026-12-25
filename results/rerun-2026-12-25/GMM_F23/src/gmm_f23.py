import os
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import torch,time,json,csv,fcntl,sys,hashlib,math,itertools,statistics
from pathlib import Path
import toy,identity_sampling as I
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
root=Path('runs/gmm_f23_cpu');root.mkdir(exist_ok=True)
ref=I.reference(Path('assets/reference.pt'),'cpu')
arms={'F2':('beta_left',.10),'Beta':('beta_left',0.),'F3':('uniform',.25),'Uniform':('uniform',0.),'F1':('uniform',.10)}
def times(a,w,arm):
 base,p=arms[arm]
 r,t=I.times(a,base)
 d,_,m,tau=a.split(1,1)
 use=(m>=.5)&(w<p)
 return torch.where(use,0.,r),torch.where(use,d,t),use.sum().item(),(m>=.5).sum().item()
@torch.no_grad()
def score(net):
 vals={f'mse{n}':(toy.generate(net,ref['noise'],n)-ref['oracle']).square().mean().item() for n in [1,2,4,8]}
 pairs=ref['pairs']
 idx=(pairs[:,0]>0)&(pairs[:,0]<pairs[:,1])&(pairs[:,1]<1)
 assert idx.sum()==36
 z=ref['grid_z'][idx];u=ref['grid_u'][idx]
 r,t=[c[:,None,None].expand(-1,256,1) for c in pairs[idx].T]
 pred=net(z.flatten(0,1),r.flatten(0,1),t.flatten(0,1)).reshape_as(z)
 vals['interior']=((pred-u)*(t-r)).square().mean().item()
 vals.update(toy.metrics(toy.generate(net,ref['noise'],1),ref['target'],toy.GMM('cpu')))
 return vals
def run(args):
 arm,k=args
 path=root/f'{arm}_{k}';path.mkdir(exist_ok=True)
 torch.manual_seed(k)
 model=toy.MeanFlow(128)
 opt=torch.optim.Adam(model.parameters(),lr=3e-4,fused=True)
 gmm=toy.GMM('cpu')
 rs=[toy.generator(b+k,'cpu') for b in [10000,20000,39000]]
 dr,tr,wr=rs
 cfg=dict(arm=arm,seed=k,sampler=arms[arm][0],alpha=arms[arm][1],batch=1024,steps=10000,identity='EMD',torch=str(torch.__version__),device='cpu',code=I.digest(__file__),ref=I.digest('assets/reference.pt'),toy=I.digest(toy.__file__),residual=I.digest(I.__file__))
 cp=path/'last.pt';history=[];nrep=noff=step=0
 if cp.exists():
  state=torch.load(cp,weights_only=True);assert cfg==state['cfg']
  if (path/'done.json').exists():return
  model.load_state_dict(state['model']);opt.load_state_dict(state['opt'])
  for rng,b in zip(rs,state['rng']):rng.set_state(b)
  torch.set_rng_state(state['cpu']);history=state['history'];step=state['step'];nrep,noff=state['counts']
 toy.atomic_json(path/'config.json',cfg)
 start=time.monotonic();first=step
 for base in range(step,10000,25):
  n=25*1024
  x=gmm.sample(n,dr);eps=torch.randn(n,2,generator=dr)
  a=torch.rand(n,4,generator=tr);w=torch.rand(n,1,generator=wr)
  r,t,nr,nt=times(a,w,arm)
  nrep+=nr;noff+=nt
  for z,rr,tt in zip(((1-t)*x+t*eps).split(1024),r.split(1024),t.split(1024)):
   opt.zero_grad(set_to_none=True)
   loss=I.residual(model,gmm,'EMD',z,rr,tt).square().mean()
   loss.backward();opt.step()
  step=base+25
  if step-first==100:print(arm,k,'100-step seconds',round(time.monotonic()-start,3),flush=True)
  if step%1000:continue
  assert all(torch.isfinite(p.grad).all() for p in model.parameters()) and all(v['step'].item()==step for v in opt.state.values())
  row=dict(arm=arm,seed=k,step=step,replaced=nrep,offdiag=noff,**score(model))
  history.append(row)
  toy.save_checkpoint(cp,dict(step=step,cfg=cfg,model=model.state_dict(),opt=opt.state_dict(),rng=[r.get_state() for r in rs],cpu=torch.get_rng_state(),history=history,counts=[nrep,noff]))
  toy.atomic_json(path/'history.json',history)
  print(arm,k,step,round(time.monotonic()-start,2),flush=True)
 toy.atomic_json(path/'done.json',history[-1])
if __name__=='__main__':
 lock=open('.gmm_f23_lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 torch.manual_seed(799);a=torch.rand(100000,4);w=torch.rand(100000,1)
 for arm,(b,p) in arms.items():
  r,t,nr,nt=times(a,w,arm)
  assert abs(nr/nt-p)<.01
  assert all(torch.equal(x,y) for x,y in zip(times(a,torch.ones_like(w),arm),I.times(a,b)))
  torch.testing.assert_close(t-r,torch.where(a[:,2:3]<.5,0.,a[:,:1]))
 print('samplers OK',time.ctime(),flush=True)
 with ProcessPoolExecutor(max_workers=20,mp_context=mp.get_context('fork')) as pool:
  list(pool.map(run,[(a,k) for k in range(8) for a in arms]))
 print('ALL COMPLETE',time.ctime(),flush=True)

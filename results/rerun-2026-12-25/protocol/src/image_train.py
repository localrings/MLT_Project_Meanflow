import sys,os,time,math,hashlib,shutil,gc,fcntl,json
from pathlib import Path
sys.path.insert(0,str(Path('.cifar/cifar10_identity').resolve()))
import core as c
import torch
from evaluation import sample,reference,integrate
gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
assert torch.cuda.device_count()==1 and torch.cuda.get_device_properties(0).pci_bus_id=={2:99,3:100,4:161,5:162}[gpu]
c.setup()
D=c.read(Path('deadline.json'))
cut=D['train'][2]-120
assert c.sha(c.BIG/'teacher.pth')=='27d1463f573556765d380b1983664d24e00a194853e0778f5af18fcdf34500de'
teacher=c.load_teacher()
data=c.images()
assert data.shape==(50000,3,32,32)
z0=torch.load(c.BIG/'noise_5000.pt',weights_only=True)
y0=torch.load(c.OUT/'cifar10_diagnostics_5k/teacher_5000.pt',weights_only=True)
ref=reference()
assert torch.equal(z0[:128],ref['noise']) and torch.equal(y0[:128],ref['oracle'])
with torch.no_grad():
 err=(integrate(teacher,z0[:16].cuda(),1.,0.,64)-y0[:16].cuda()).square().mean().item()
 print('teacher check',err);assert err<1e-5
def draw(gen,extra,arm):
 idx=torch.randint(len(data),(128,),generator=gen)
 flip=torch.rand(128,generator=gen)<.5
 x=c.normalize(data[idx]);x=torch.where(c.wide(flip.cuda()),x.flip([-1]),x)
 eps=torch.randn(x.shape,generator=gen).cuda()
 d,w,m,tau=torch.rand(4,128,generator=gen).cuda()
 if arm=='F1':
  take=torch.rand(128,generator=extra).cuda()<.1
  r=torch.where(take,0.,w*(1-d));t=r+d
 else:
  take=w<.1
  if arm.startswith('E'):r,t=1-d,torch.ones_like(d);a,b=torch.zeros_like(d),d
  else:r,t=torch.zeros_like(d),d;a,b=1-d,torch.ones_like(d)
  if arm.endswith('uniform'):a=(1-d)*(w/.1);b=a+d
  r,t=torch.where(take,a,r),torch.where(take,b,t)
 diag=m<.5
 r,t=torch.where(diag,tau,r),torch.where(diag,tau,t)
 return (1-c.wide(t))*x+c.wide(t)*eps,r,t,torch.stack([take&~diag,~diag])
def create(k):
 st=c.Student(teacher,k)
 return st,torch.optim.Adam(st.parameters(),lr=.0001),c.rng(19000+k),c.rng(39000+k)
def update(bundle,arm):
 st,opt,g,h=bundle
 z,r,t,m=draw(g,h,arm)
 opt.zero_grad(set_to_none=True)
 total=torch.zeros((),device='cuda')
 for a,b,d in zip(z.split(16),r.split(16),t.split(16)):
  loss=c.residual(st,teacher,a,b,d,'LMD' if arm.startswith('G') else 'EMD').square().mean()/8
  loss.backward();total+=loss.detach()
 assert torch.isfinite(total)
 opt.step()
 return total.item(),m
def state(obj):
 st,opt,g,h=obj
 return dict(model=st.state_dict(),opt=opt.state_dict(),g=g.get_state(),h=h.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
def restore(obj,cp):
 st,opt,g,h=obj
 st.load_state_dict(cp['model']);opt.load_state_dict(cp['opt'])
 g.set_state(cp['g']);h.set_state(cp['h']);torch.set_rng_state(cp['cpu']);torch.cuda.set_rng_state(cp['cuda'])
def smoke(arm):
 a,b=[draw(c.rng(19000),c.rng(39000),arm[0]+'_'+q) for q in ['target','uniform']]
 assert torch.equal(a[3],b[3])
 for u,v in zip(a[:3],b[:3]):assert torch.equal(u[~a[3][0]],v[~a[3][0]])
 torch.testing.assert_close(a[2]-a[1],b[2]-b[1])
 obj=create(0)
 z,r,t,_=a
 with torch.no_grad():
  torch.testing.assert_close(c.residual(obj[0],teacher,z[:2],t[:2],t[:2],'EMD'),c.residual(obj[0],teacher,z[:2],t[:2],t[:2],'LMD'))
 update(obj,arm)
 assert all(torch.isfinite(p.grad).all() for p in obj[0].parameters() if p.grad is not None)
 path=Path(f'.test{gpu}.pt');c.save(path,state(obj))
 l,m=update(obj,arm)
 expected=[p.detach().cpu() for p in obj[0].parameters()]
 del obj
 obj=create(0);restore(obj,torch.load(path,map_location='cpu',weights_only=True));path.unlink()
 v,n=update(obj,arm)
 assert torch.equal(m,n) and abs(l-v)<1e-5
 for p,q in zip(obj[0].parameters(),expected):torch.testing.assert_close(p.cpu(),q,rtol=1e-4,atol=2e-6)
 for j in range(18):update(obj,arm)
 start=c.clock()
 for j in range(50):update(obj,arm)
 sec=(c.clock()-start)/50
 c.dump(Path(f'logs/speed{gpu}.json'),dict(arm=arm,seconds=sec,peak=torch.cuda.max_memory_allocated()))
 print(arm,'smoke OK',sec)
def train(arm,k,budget):
 p=Path('runs')/f'img_{arm}_{k}';p.mkdir(exist_ok=True)
 milestone=p/f'{budget}.pt'
 cfg=dict(arm=arm,seed=k,source=c.sha(Path(__file__)),core=c.sha(Path(c.__file__)),torch=str(torch.__version__),batch=128,micro=16)
 obj=create(k);st,opt,g,h=obj
 j=0;cnt=[0,0];cp=p/'latest.pt'
 if cp.exists():
  d=torch.load(cp,map_location='cpu',weights_only=True)
  assert d['cfg']==cfg
  j=d['step'];cnt=d['cnt'];restore(obj,d);del d
  assert all(s['step'].item()==j for s in opt.state.values())
 start=c.clock();begin=j
 masks=[]
 while j<budget:
  if time.time()>cut:
   if j>begin:c.save(cp,dict(**state(obj),step=j,cfg=cfg,cnt=cnt))
   sys.exit()
  loss,mask=update(obj,arm);masks.append(mask);j+=1
  if j%50==0:
   stacked=torch.stack(masks).cpu();masks=[]
   cnt=[v+int(w) for v,w in zip(cnt,stacked.sum((0,2)))]
   sec=(c.clock()-start)/(j-begin)
   print(arm,k,j,loss,sec,cnt,flush=True)
   log=dict(step=j,loss=loss,seconds=sec,rate=cnt[0]/cnt[1],mask=hashlib.sha256(stacked.numpy().tobytes()).hexdigest())
   if j%500==0:
    with torch.no_grad():log['mse128']=(torch.cat([sample(st,x.cuda(),1).cpu() for x in z0[:128].split(16)])-y0[:128]).square().mean().item()
   c.dump(p/f'log{j}.json',log)
   if j%1000==0:
    assert all(v['step'].item()==j for v in opt.state.values())
    c.save(cp,dict(**state(obj),step=j,cfg=cfg,cnt=cnt))
 if not milestone.exists():os.link(cp,milestone)
 out=p/f'mse{budget}.json'
 if not out.exists():
  with torch.no_grad():
   pred=torch.cat([sample(st,x.cuda(),1).cpu() for x in z0.split(16)])
   c.dump(out,dict(**cfg,step=j,nfe=1,n=5000,pixel_mse=(pred-y0).square().mean().item()))
arm={2:'E_target',3:'E_uniform',4:'F1',5:'G_target'}[gpu]
if gpu in [2,3,5] and not Path(f'logs/speed{gpu}.json').exists():smoke(arm)
if gpu==4:
 while not Path('logs/speed2.json').exists():
  if time.time()>cut:sys.exit()
  time.sleep(5)
if gpu==5:
 for k in range(3):
  if time.time()+11000*c.read(Path('logs/speed5.json'))['seconds']>cut:break
  for q in ['G_target','G_uniform']:train(q,k,5000)
else:
 for k in range(3):train(arm,k,5000)
 if gpu in [2,3]:
  while not all(Path(f'runs/img_E_{q}_2/mse5000.json').exists() for q in ['target','uniform']):
   if time.time()>cut:sys.exit()
   time.sleep(5)
  sec=max(c.read(Path(f'runs/img_E_{q}_2/log5000.json'))['seconds'] for q in ['target','uniform'])
 else:sec=c.read(Path('runs/img_F1_2/log5000.json'))['seconds']
 if time.time()+16500*sec<cut:
  for k in range(3):train(arm,k,10000)

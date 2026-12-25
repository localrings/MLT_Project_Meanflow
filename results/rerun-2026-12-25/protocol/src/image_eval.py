import sys,os,time,json,fcntl
from pathlib import Path
sys.path.insert(0,str(Path('.cifar/cifar10_identity').resolve()))
import torch,core as c,evaluation as ev,numpy as np
gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
assert torch.cuda.device_count()==1 and torch.cuda.get_device_properties(0).pci_bus_id=={2:99,3:100,4:161,5:162}[gpu]
c.setup()
teacher=c.load_teacher()
model=c.Student(teacher,0)
inc=ev.feature_net()
real=ev.real_stats()
z=torch.load(c.BIG/'noise_5000.pt',weights_only=True)
y=torch.load(c.OUT/'cifar10_diagnostics_5k/teacher_5000.pt',weights_only=True)
end=c.read(Path('deadline.json'))['freeze'][2]
@torch.no_grad()
def measure(cp,n):
 out=cp.with_name(f'full_{cp.stem}_{n}.json')
 with open(str(out)+'.lock','w') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  if out.exists():return
  t=time.time()
  state=torch.load(cp,map_location='cpu',weights_only=True)
  assert state['step']==int(cp.stem)
  cfg=state['cfg']
  model.load_state_dict(state['model']);del state
  preds=[];feats=[]
  for x in z.split(16):
   if time.time()>end-45:sys.exit()
   pred=ev.sample(model,x.cuda(),n)
   preds.append(pred.cpu());feats.append(ev.features(inc,pred))
  mse=(torch.cat(preds)-y).square().mean().item()
  if n==1:assert abs(mse-c.read(cp.with_name(f'mse{cp.stem}.json'))['pixel_mse'])<1e-6
  fid=ev.frechet(real,*ev.moments(np.concatenate(feats)))
  print(cp,n,mse,fid,flush=True)
  c.dump(out,dict(**cfg,step=int(cp.stem),nfe=n,n=len(z),pixel_mse=mse,fid_real=fid,seconds=time.time()-t))
for n in [1,2,4,8]:
 for p in sorted(Path('runs').glob('img_*')):
  for b in ['5000','10000']:
   cp=p/(b+'.pt')
   if cp.exists() and (p/f'mse{b}.json').exists() and time.time()<end-120:measure(cp,n)

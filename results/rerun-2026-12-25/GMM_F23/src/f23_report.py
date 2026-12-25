import csv,statistics as st,json,math
from pathlib import Path
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
torch.set_num_threads(1)
root=Path('runs/gmm_f23_cpu');out=Path('results/GMM_F23');out.mkdir(exist_ok=True)
def save(name,rows):
 tmp=out/(name+'.tmp')
 with tmp.open('w') as file:
  w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 tmp.replace(out/(name+'.csv'))
arms=['Beta','F2','Uniform','F1','F3']
contrasts=[('F2','Beta'),('F3','Uniform'),('F1','Uniform'),('F3','F1')]
labels=['F2 − Beta-left','F3 − Uniform','F1 − Uniform','F3 − F1']
r={};rows=[];checks=[]
for k in range(8):
 for a in arms:
  p=root/f'{a}_{k}'
  state=torch.load(p/'last.pt',map_location='cpu',weights_only=True)
  assert state['cfg']['arm']==a and state['cfg']['seed']==k and state['step']==10000
  assert all(v['step'].item()==10000 for v in state['opt']['state'].values())
  if a==arms[0]:anchors=state['rng']
  else:assert all(torch.equal(x,y) for x,y in zip(anchors,state['rng']))
  for row in state['history']:
   assert all(math.isfinite(x) for q,x in row.items() if q!='arm')
   rows.append(row);r[a,k,row['step']]=row
  checks.append(dict(arm=a,seed=k,rate=row['replaced']/row['offdiag'],adam_steps=10000,rng_aligned=True))
 assert r['F1',k,10000]['replaced']==r['F2',k,10000]['replaced']
assert len(r)==400
save('history',rows);save('checks',checks)
summary=[];diffs=[]
def interval(d):return 2.3646242516*st.stdev(d)/math.sqrt(len(d))
for budget in [5000,10000]:
 for a,b in contrasts:
  for key in ['mse1','mse2','mse4','mse8','interior','sw2']:
   x=[r[a,k,budget][key] for k in range(8)]
   y=[r[b,k,budget][key] for k in range(8)]
   d=[i-j for i,j in zip(x,y)]
   for k in range(8):diffs.append(dict(step=budget,arm=a,baseline=b,metric=key,seed=k,value=x[k],reference=y[k],delta=d[k]))
   m=st.mean(d);h=interval(d)
   summary.append(dict(step=budget,arm=a,baseline=b,metric=key,n=8,arm_mean=st.mean(x),baseline_mean=st.mean(y),relative_reduction=1-st.mean(x)/st.mean(y),mean_diff=m,sample_sd=st.stdev(d),ci_low=m-h,ci_high=m+h,improved=sum(z<0 for z in d)))
   if key=='mse1':print(budget,a,b,st.mean(x),st.mean(y),m,h,summary[-1]['improved'])
save('paired',diffs);save('summary',summary)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(11,4.5))
for ax,(a,b),title in zip(axes,contrasts,['F2 vs Beta-left','F3 vs Uniform']):
 sub=[z for z in summary if z['arm']==a and z['baseline']==b and z['step']==10000 and z['metric'].startswith('mse')]
 xx=np.arange(4)
 ax.axhline(0,color='#253349',lw=1)
 for j,z in enumerate(sub):
  d=np.array([r[a,k,10000][z['metric']]-r[b,k,10000][z['metric']] for k in range(8)])
  ax.scatter(j+np.linspace(-.13,.13,8),d,color='#8190a4',s=18,alpha=.6)
  ax.errorbar(j,d.mean(),yerr=interval(d),fmt='D',ms=6,color='#007867',capsize=5,lw=2)
 ax.set_xticks(xx,['1','2','4','8']);ax.set_xlabel('Function evaluations (NFE)');ax.set_title(title,loc='left',weight='bold')
 ax.grid(axis='y',alpha=.18);ax.ticklabel_format(style='sci',axis='y',scilimits=(-3,-3))
axes[0].set_ylabel('Change in per-coordinate map MSE')
fig.suptitle('GMM  /  EMD sampling interventions at 10,000 updates',x=.04,ha='left',weight='bold',size=15)
fig.text(.04,.025,'Gray points show 8 paired seeds. Diamonds show means with pointwise 95% t intervals. Negative changes favor the intervention.',size=9)
fig.tight_layout(rect=[.02,.07,1,.95])
for ext in ('png','pdf'):fig.savefig(out/f'F23.{ext}',dpi=180)

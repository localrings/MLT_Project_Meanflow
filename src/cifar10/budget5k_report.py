"""Aggregate the prespecified 5k endpoint and audit continuation states."""
import csv
import json
from pathlib import Path
import statistics
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import BIG,OUT,JOBS,dump,read,sha

def table(file,rows):
    with (OUT/file).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def main():
    rows=[];history=[];paired=[];summary=[];rng_by_seed={}
    digest=sha(OUT/'protocol.json')
    for ident,s,seed in JOBS:
        name=f'{ident}_{s}_seed{seed}';out=OUT/name
        cp=torch.load(BIG/'budget5k_fp32'/name/'latest.pt',map_location='cpu',weights_only=True)
        assert cp['step']==5000 and cp['protocol']==digest and cp['job']==(ident,s,seed)
        assert all(v['step'].item()==5000 for v in cp['optimizer']['state'].values())
        assert all(cp[k].numel()>0 for k in ('rng','global_cpu_rng','global_cuda_rng'))
        if seed in rng_by_seed:assert torch.equal(cp['rng'],rng_by_seed[seed])
        rng_by_seed[seed]=cp['rng']
        rec=read(out/'done.json');hist=read(out/'history.json')
        assert [v['step'] for v in hist]==list(range(500,5001,500))
        assert hist[-1]['fid5k']==rec['quality']['1']['fid'] and rec['quality']['1']['fid_n']==5000
        assert all(a['map_mse']==b['map_mse'] for a,b in zip(hist,cp['history']))
        for v in hist:
            history.append(dict(identity=ident,sampler=s,seed=seed,step=v['step'],map_mse=v['map_mse'],
                                train_seconds=v['train_seconds']))
        rows.append(dict(identity=ident,sampler=s,seed=seed,map_mse=hist[-1]['map_mse'],
                         fid5k=hist[-1]['fid5k'],gpu_hours=rec['train_gpu_hours'],peak_GiB=rec['peak_GiB']))
        del cp
    table('per_seed_5k.csv',rows);table('map_history_5k.csv',history)
    for metric in ('map_mse','fid5k'):
        values={(r['identity'],r['sampler'],r['seed']):r[metric] for r in rows}
        for ident in ('EMD','LMD'):
            for s in ('data','uniform','noise'):
                v=[values[ident,s,k] for k in range(3)]
                summary.append(dict(metric=metric,identity=ident,sampler=s,mean=statistics.mean(v),sd=statistics.stdev(v)))
        for seed in range(3):
            de,dl=[values[i,'noise',seed]-values[i,'data',seed] for i in ('EMD','LMD')]
            paired.append(dict(metric=metric,seed=seed,D_E=de,D_L=dl,interaction=de-dl,reversal=int(de>0 and dl<0)))
    table('paired_5k.csv',paired);table('summary_5k.csv',summary)
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True,layout='constrained')
    for ax,ident in zip(axes,('EMD','LMD')):
        for s in ('data','uniform','noise'):
            series=[statistics.mean(r['map_mse'] for r in history if (r['step'],r['sampler'],r['identity'])==(step,s,ident))
                    for step in range(500,5001,500)]
            ax.plot(range(500,5001,500),series,label=s)
        ax.set(xlabel='Optimizer updates',title=ident,ylabel='Coordinate Map MSE');ax.legend()
    fig.savefig(OUT/'map_convergence_5k.png',dpi=170);plt.close(fig)
    cfg=read(OUT/'protocol.json')
    msg=['# CIFAR-10 · 5k training budget','',f"18/18 final checkpoints verified. Training precision: {cfg['precision']}.",
         'Map MSE is the unclipped coordinate mean on a shared 128-noise high-accuracy reference. FID-5K uses one NFE at step 5000.','']
    for metric in ('map_mse','fid5k'):
        sub=[r for r in paired if r['metric']==metric]
        msg.append(f"{metric}: {sum(r['reversal'] for r in sub)}/3 paired reversals; mean interaction {statistics.mean(r['interaction'] for r in sub):.6g}.")
    msg+=['','The prespecified hypothesis was an endpoint preference reversal. The data above measure it with three seeds, one fixed teacher and one training budget.',
          'See per_seed_5k.csv, paired_5k.csv, summary_5k.csv, map_history_5k.csv and protocol.json.']
    (OUT/'HANDOFF.md').write_text('\n'.join(msg))
    dump(OUT/'audit_5k.json',dict(models=len(rows),updates=5000,paired_rng_seeds=len(rng_by_seed),history_rows=len(history)))

if __name__=='__main__':main()

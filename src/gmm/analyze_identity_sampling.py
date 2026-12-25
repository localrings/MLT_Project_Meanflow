"""Aggregate all 80 completed runs. Run with the study's Python environment."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import torch

from identity_sampling import IDENTITIES, STRATEGIES, ROOT, REFERENCE, digest
import toy


LABELS = ['Data','Beta-left','Uniform','Beta-right','Noise']
COLORS = ['#0c7193','#4596a6','#656566','#cf8850','#a3472a']
T95 = 2.3646242516  # two-sided Student-t critical value, 7 df


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stats(values):
    x=np.array(values,dtype=float)
    assert x.shape==(8,) and np.isfinite(x).all()
    mean=x.mean()
    sd=x.std(ddof=1)
    half=T95*sd/np.sqrt(len(x))
    return dict(mean=mean,sd=sd,ci_low=mean-half,ci_high=mean+half)


def heatmaps(root, groups, pairs, field, title):
    means=np.array([np.mean([a[field] for a in groups[key]],axis=0) for key in groups])
    norm=PowerNorm(.35,vmin=0,vmax=means.max())
    r,t=pairs.T
    fig,axes=plt.subplots(2,5,figsize=(12,5.1),sharex=True,sharey=True,layout='constrained')
    for ax,((ident,s),values) in zip(axes.flat,zip(groups,means)):
        grid=np.full((11,11),np.nan)
        grid[np.rint(t*10).astype(int),np.rint(r*10).astype(int)]=values
        image=ax.imshow(grid,origin='lower',extent=(-.05,1.05,-.05,1.05),cmap='viridis',
                        interpolation='nearest',norm=norm)
        ax.set(xticks=[0,.5,1],yticks=[0,.5,1])
        if ident=='EMD': ax.set_title(LABELS[STRATEGIES.index(s)])
        else: ax.set_xlabel('r (destination)')
        if s=='data': ax.set_ylabel(ident+'\nt (source)')
    fig.colorbar(image,ax=axes,label='Mean squared norm',shrink=.85)
    fig.suptitle(title+' · mean of 8 seeds')
    fig.savefig(root/(field+'_heatmaps.png'),dpi=180)
    plt.close(fig)


def generate_figures(root, groups, summaries, ref):
    fig,ax=plt.subplots(figsize=(7.6,4.4),layout='constrained')
    for i,ident in enumerate(IDENTITIES):
        vals=[row for row in summaries if row['identity']==ident and row['metric']=='map_mse']
        x=np.arange(5)+.035*(2*i-1)
        ax.errorbar(x,[v['mean'] for v in vals],yerr=[v['mean']-v['ci_low'] for v in vals],
                    fmt=['o-','s--'][i],color=['#155d85','#ae4a22'][i],capsize=4,label=ident)
    ax.set(xticks=np.arange(5),xticklabels=LABELS,ylabel='One-step map MSE',
           title='Sampling–identity interaction · mean and 95% t interval')
    ax.grid(axis='y',alpha=.2)
    ax.legend()
    fig.savefig(root/'interaction.png',dpi=190)
    ax.set_yscale('log')
    fig.savefig(root/'interaction_log.png',dpi=190)
    plt.close(fig)
    fig,axes=plt.subplots(2,6,figsize=(13.4,4.8),sharex=True,sharey=True,layout='constrained')
    # Fix seed before viewing results; every panel uses all 4096 draws.
    for i,ident in enumerate(IDENTITIES):
        for j,s in enumerate(STRATEGIES):
            v=groups[ident,s][0]['samples']
            axes[i,j].scatter(*v.T,s=1.1,alpha=.32,color='#1c6980',rasterized=True)
            if i==0: axes[i,j].set_title(LABELS[j])
        axes[i,-1].scatter(*ref['target'].numpy().T,s=1.1,alpha=.32,color='#4b6150')
        axes[i,0].set_ylabel(ident)
    axes[0,-1].set_title('True GMM')
    for ax in axes.flat: ax.set(aspect='equal',xlim=(-3.6,3.6),ylim=(-3.6,3.6),xticks=[-2,0,2],yticks=[-2,0,2])
    fig.suptitle('One-step samples · fixed training seed 0')
    fig.savefig(root/'samples.png',dpi=180)
    plt.close(fig)
    pairs=ref['pairs'].numpy()
    for field,title in [('map_error','Flow map error'),('EMD','Eulerian residual'),('LMD','Lagrangian residual')]:
        heatmaps(root,groups,pairs,field,title)
    fig,axes=plt.subplots(2,3,figsize=(12,6.4),layout='constrained')
    for i,ident in enumerate(IDENTITIES):
        for j,s in enumerate(STRATEGIES):
            models=groups[ident,s]
            for col,(field,mask,coord) in enumerate([('EMD',pairs[:,0]==0,1),('LMD',pairs[:,1]==1,0)]):
                values=np.array([m[field][mask] for m in models])
                axes[i,col].plot(pairs[mask,coord],values.mean(0),color=COLORS[j],label=LABELS[j])
            histories=np.array([[row['map_mse'] for row in m['history']] for m in models])
            axes[i,2].plot(np.arange(1,11)*1000,histories.mean(0),color=COLORS[j],label=LABELS[j])
        for ax,label in zip(axes[i],['t on r = 0','r on t = 1','Training step']):
            ax.set(xlabel=label,yscale='log')
            ax.grid(alpha=.2)
        axes[i,0].set_ylabel(ident+' training\nMean squared norm')
    for ax,title in zip(axes[0],['Eulerian residual','Lagrangian residual','One-step map MSE']):
        ax.set_title(title)
    axes[0,2].legend(fontsize=8,ncol=2)
    fig.savefig(root/'residual_convergence.png',dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--reference',type=Path,default=REFERENCE)
    a=parser.parse_args()
    ref=torch.load(a.reference,map_location='cpu',weights_only=False)
    sha=digest(a.reference)
    pairs=ref['pairs'].numpy()
    groups={}
    raw=[]
    summaries=[]
    metrics=('map_mse','sw2','off_mode','train_seconds','wall_seconds','mean_grid_map_error',
             'mean_interior_map_error','mean_emd_r0','mean_lmd_t1','map_mse_per_coordinate')
    common=None
    paired_rng={}
    torch.set_num_threads(2)
    audit_model=toy.MeanFlow()
    max_reload_error=0.
    for ident in IDENTITIES:
        for s in STRATEGIES:
            group=groups[ident,s]=[]
            for seed in range(8):
                folder=a.root/f'{ident}_{s}_seed{seed}'
                cfg=json.loads((folder/'config.json').read_text())
                assert (cfg['identity'],cfg['strategy'],cfg['seed'])==(ident,s,seed)
                fixed={k:v for k,v in cfg.items() if k not in ('identity','strategy','seed')}
                if common is None: common=fixed
                assert fixed==common and cfg['reference_sha256']==sha
                assert cfg['steps']==10000 and cfg['eval_every']==1000 and cfg['batch']==1024
                row=json.loads((folder/'done.json').read_text())
                history=json.loads((folder/'history.json').read_text())
                assert (row['identity'],row['strategy'],row['seed'],row['steps'])==(ident,s,seed,10000)
                assert [v['step'] for v in history]==list(range(1000,10001,1000))
                assert row['map_mse']==history[-1]['map_mse'] and (folder/'last.pt').stat().st_size>0
                with np.load(folder/'evaluation.npz') as f: data=dict(f)
                cp=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
                assert cp['step']==10000 and cp['history']==history
                assert all(float(v['step'])==10000 for v in cp['optimizer']['state'].values())
                states=(cp['dr'],cp['tr'])
                if seed in paired_rng:
                    assert all(torch.equal(x,y) for x,y in zip(states,paired_rng[seed]))
                else:
                    paired_rng[seed]=states
                audit_model.load_state_dict(cp['model'])
                restored=toy.generate(audit_model,ref['noise'],1).numpy()
                np.testing.assert_allclose(data['samples'],restored,atol=2e-5,rtol=2e-5)
                max_reload_error=max(max_reload_error,float(np.max(np.abs(restored-data['samples']))))
                assert np.array_equal(data['pairs'],pairs)
                assert all(np.isfinite(v).all() for v in data.values())
                assert (data['map_error'][pairs[:,0]==pairs[:,1]]==0).all()
                np.testing.assert_allclose(np.square(data['samples']-ref['oracle'].numpy()).sum(1).mean(),
                                           row['map_mse'],rtol=1e-5)
                row.update(mean_grid_map_error=data['map_error'].mean(),
                           mean_interior_map_error=data['map_error'][(pairs[:,0]>0)&(pairs[:,1]<1)&(pairs[:,1]>pairs[:,0])].mean(),
                           mean_emd_r0=data['EMD'][pairs[:,0]==0].mean(),
                           mean_lmd_t1=data['LMD'][pairs[:,1]==1].mean())
                raw.append(row)
                group.append(dict(**data,history=history))
            for metric in metrics:
                summaries.append(dict(identity=ident,strategy=s,metric=metric,**stats([v[metric] for v in raw[-8:]])))
    write_csv(a.root/'per_seed.csv',raw)
    write_csv(a.root/'summary.csv',summaries)
    scores={(r['identity'],r['strategy'],r['seed']):r['map_mse'] for r in raw}
    paired=[]
    for seed in range(8):
        de,dl=[scores[i,'noise',seed]-scores[i,'data',seed] for i in IDENTITIES]
        paired.append(dict(seed=seed,D_E=de,D_L=dl,interaction=de-dl))
    write_csv(a.root/'paired.csv',paired)
    write_csv(a.root/'contrasts.csv',[dict(contrast=k,**stats([r[k] for r in paired])) for k in ('D_E','D_L','interaction')])
    generate_figures(a.root,groups,summaries,ref)
    toy.atomic_json(a.root/'audit.json',dict(runs=len(raw),optimizer_steps_each=10000,
        paired_rng_seeds=len(paired_rng),checkpoints_reloaded=len(raw),
        max_cpu_gpu_sample_abs_difference=max_reload_error,reference_sha256=sha))


if __name__=='__main__':
    main()

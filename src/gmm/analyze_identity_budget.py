"""Audit the budget extension, export coordinate-MSE histories and compare budgets."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import torch

import toy
import identity_sampling as old
from analyze_identity_sampling import COLORS, LABELS, stats, write_csv
from identity_budget import ROOT, JOBS, job_name, check_state, read


STEPS=np.arange(1,51)*1000
KEY_STEPS=(1000,5000,10000,20000,30000,40000,50000)
METRICS=('map_mse','sw2','off_mode','mode_tv','train_seconds')


def audit(root,baseline,reference):
    ref=old.reference(reference,'cpu')
    manifest=read(root/'preflight.json')
    assert manifest['reference_sha256']==old.digest(reference)
    pairs=ref['pairs'].numpy()
    model=toy.MeanFlow()
    histories=[]
    domains=[]
    costs=[]
    fields={}
    plots={}
    states={}
    max_error=0.
    for ident,s,seed in JOBS:
        name=job_name(ident,s,seed)
        parent,child=baseline/name,root/name
        assert old.digest(parent/'last.pt')==manifest['checkpoint_hashes'][name]
        prior_cfg,cfg=[read(p/'config.json') for p in (parent,child)]
        assert cfg==dict(prior_cfg,steps=50000,branch_step=10000,parent_checkpoint_sha256=manifest['checkpoint_hashes'][name])
        cp=torch.load(child/'last.pt',map_location='cpu',weights_only=False)
        check_state(cp,50000)
        history=read(child/'history.json')
        assert history==cp['history'] and history[:10]==read(parent/'history.json')
        for k in ('dr','tr'):
            if (seed,k) in states: assert torch.equal(states[seed,k],cp[k])
            states[seed,k]=cp[k]
        metrics=read(child/'done.json')
        assert (metrics['identity'],metrics['strategy'],metrics['seed'],metrics['steps'])==(ident,s,seed,50000)
        model.load_state_dict(cp['model'])
        predicted=toy.generate(model,ref['noise'],1).numpy()
        for row in history:
            assert row['map_mse_per_coordinate']==row['map_mse']/2
            item=dict(identity=ident,strategy=s,seed=seed,step=row['step'],loss=row['loss'],
                      map_mse=row['map_mse_per_coordinate'])
            item.update({k:row[k] for k in METRICS if k!='map_mse'})
            assert all(np.isfinite(item[k]) for k in (*METRICS,'loss'))
            histories.append(item)
        assert metrics['map_mse_per_coordinate']==histories[-1]['map_mse']
        prior_cp=torch.load(parent/'last.pt',map_location='cpu',weights_only=False)
        costs.append(dict(identity=ident,strategy=s,seed=seed,
            additional_train_seconds=cp['seconds']-prior_cp['seconds'],
            additional_wall_seconds=metrics['wall_seconds']-prior_cp['wall'],
            cumulative_train_seconds=cp['seconds']))
        for step,folder in ((10000,parent),(50000,child)):
            with np.load(folder/'evaluation.npz') as data:
                assert np.array_equal(data['pairs'],pairs)
                arr={k:data[k] for k in ('map_error','EMD','LMD')}
                arr['map_error']=arr['map_error']/2
                assert all(np.isfinite(a).all() for a in arr.values())
                assert (arr['map_error'][pairs[:,0]==pairs[:,1]]==0).all()
                sample=data['samples']
                empirical=np.square(sample-ref['oracle'].numpy()).mean()
                np.testing.assert_allclose(empirical,history[step//1000-1]['map_mse_per_coordinate'],rtol=2e-5)
                if step==50000:
                    np.testing.assert_allclose(predicted,sample,atol=2e-5,rtol=2e-5)
                    max_error=max(max_error,float(abs(sample-predicted).max()))
                if seed==0: plots[step,ident,s]=sample
                for k,val in arr.items():
                    fields.setdefault((step,ident,s,k),[]).append(val)
                interior=(pairs[:,0]>0)&(pairs[:,1]<1)&(pairs[:,1]>pairs[:,0])
                domains.append(dict(identity=ident,strategy=s,seed=seed,step=step,
                    grid_map_mse=float(arr['map_error'].mean()),
                    interior_map_mse=float(arr['map_error'][interior].mean()),
                    eulerian_r0=float(arr['EMD'][pairs[:,0]==0].mean()),
                    lagrangian_t1=float(arr['LMD'][pairs[:,1]==1].mean())))
    write_csv(root/'history_coordinate.csv',histories)
    write_csv(root/'domain_per_seed.csv',domains)
    write_csv(root/'cost_per_seed.csv',costs)
    toy.atomic_json(root/'audit.json',dict(checkpoints_reloaded=80,unchanged_parent_hashes=80,
        history_rows=len(histories),original_history_rows=800,final_adam_step=50000,
        new_updates=3200000,paired_seeds=8,reference_sha256=manifest['reference_sha256'],
        max_cpu_gpu_sample_difference=max_error))
    return histories,domains,costs,pairs,fields,plots,ref['target'].numpy()


def aggregate(root,histories,domains,costs):
    index={(v['step'],v['identity'],v['strategy'],v['seed']):v for v in histories}
    assert len(index)==4000
    curves={}
    group_rows=[]
    paired=[]
    contrasts=[]
    competitors=[]
    for step in STEPS:
        scores={}
        for ident in old.IDENTITIES:
            for s in old.STRATEGIES:
                rows=[index[step,ident,s,k] for k in range(8)]
                scores[ident,s]=np.array([v['map_mse'] for v in rows])
                for metric in METRICS:
                    values=[v[metric] for v in rows]
                    summary=stats(values)
                    group_rows.append(dict(step=step,identity=ident,strategy=s,metric=metric,**summary))
                    curves.setdefault((ident,s,metric),[]).append(summary)
        de,dl=[scores[i,'noise']-scores[i,'data'] for i in old.IDENTITIES]
        gap=scores['LMD','noise']-scores['EMD','data']
        reversal=(de>0)&(dl<0)
        for k in range(8):
            paired.append(dict(step=step,seed=k,D_E=de[k],D_L=dl[k],interaction=de[k]-dl[k],gap=gap[k],
                               reversal=int(reversal[k])))
        entry=dict(step=step,reversal_seeds=int(reversal.sum()),
                   ratio_of_means=scores['LMD','noise'].mean()/scores['EMD','data'].mean())
        for name,values in [('D_E',de),('D_L',dl),('interaction',de-dl),('gap',gap)]:
            entry.update({name+'_'+k:v for k,v in stats(values).items()})
        contrasts.append(entry)
        if step in KEY_STEPS:
            for ident,anchor in [('EMD','data'),('LMD','noise')]:
                for s in old.STRATEGIES[1:4]:
                    diff=scores[ident,s]-scores[ident,anchor]
                    competitors.append(dict(step=step,identity=ident,strategy=s,anchor=anchor,
                                            better_seeds=int((diff<0).sum()),**stats(diff)))
    write_csv(root/'group_summary.csv',group_rows)
    write_csv(root/'key_budgets.csv',[v for v in group_rows if v['step'] in KEY_STEPS])
    write_csv(root/'paired_per_seed.csv',paired)
    write_csv(root/'contrasts.csv',contrasts)
    write_csv(root/'key_contrasts.csv',[v for v in contrasts if v['step'] in KEY_STEPS])
    write_csv(root/'continuous_vs_anchor.csv',competitors)
    budget_changes=[]
    def changes(label,early,late):
        diff=np.asarray(late)-np.asarray(early)
        budget_changes.append(dict(quantity=label,mean_10k=np.mean(early),mean_50k=np.mean(late),
                                   decreased_seeds=int((diff<0).sum()),**stats(diff)))
    for ident in old.IDENTITIES:
        for s in old.STRATEGIES:
            changes(ident+' '+s,*[[index[b,ident,s,k]['map_mse'] for k in range(8)] for b in (10000,50000)])
    for key in ('D_E','D_L','interaction','gap'):
        changes(key,*[[r[key] for r in paired if r['step']==b] for b in (10000,50000)])
    write_csv(root/'paired_50k_minus_10k.csv',budget_changes)
    domain_summary=[]
    changes=[]
    time_summary=[]
    for ident in old.IDENTITIES:
        for s in old.STRATEGIES:
            sub=[v for v in domains if v['identity']==ident and v['strategy']==s]
            for key in ('grid_map_mse','interior_map_mse','eulerian_r0','lagrangian_t1'):
                budgets=[]
                for step in (10000,50000):
                    vals=np.array([v[key] for v in sorted(sub,key=lambda x:x['seed']) if v['step']==step])
                    budgets.append(vals)
                    domain_summary.append(dict(identity=ident,strategy=s,step=step,metric=key,**stats(vals)))
                changes.append(dict(identity=ident,strategy=s,metric=key,**stats(budgets[1]-budgets[0])))
            sub=[v for v in costs if v['identity']==ident and v['strategy']==s]
            for key in ('additional_train_seconds','additional_wall_seconds','cumulative_train_seconds'):
                time_summary.append(dict(identity=ident,strategy=s,metric=key,**stats([v[key] for v in sub])))
    write_csv(root/'domain_summary.csv',domain_summary)
    write_csv(root/'domain_paired_changes.csv',changes)
    write_csv(root/'cost_summary.csv',time_summary)
    return curves,contrasts


def line(ax, y, color, label):
    mean=np.array([v['mean'] for v in y])
    se=np.array([v['sd'] for v in y])/np.sqrt(8)
    ax.plot(STEPS/1000,mean,color=color,label=label)
    ax.fill_between(STEPS/1000,mean-se,mean+se,color=color,alpha=.15)
    ax.set_xlim(0,50)


def figures(root,curves,contrasts,pairs,fields,samples,truth):
    def save(fig,name):
        fig.savefig(root/name,dpi=170)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.1),sharey=True,layout='constrained')
    for ax,ident in zip(axes,old.IDENTITIES):
        for j,s in enumerate(old.STRATEGIES):
            line(ax,curves[ident,s,'map_mse'],COLORS[j],LABELS[j])
        ax.set(title=ident,xlabel='Cumulative steps (thousands)',yscale='log')
        ax.axvline(10,color='0.45',ls=':',lw=1)
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('One-step MSE per coordinate')
    axes[1].legend(fontsize=8)
    fig.suptitle('Training convergence · eight-seed mean ± one standard error')
    save(fig,'fig1_convergence.png')
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True,layout='constrained')
    for ax,step in zip(axes,(10000,30000,50000)):
        for j,ident in enumerate(old.IDENTITIES):
            vals=[curves[ident,s,'map_mse'][step//1000-1] for s in old.STRATEGIES]
            ax.errorbar(np.arange(5)+.035*(2*j-1),[v['mean'] for v in vals],
                        yerr=[v['sd']/np.sqrt(8) for v in vals],fmt=['o-','s--'][j],
                        color=['#145d85','#ae4a22'][j],capsize=3,label=ident)
        ax.set(title=f'{step//1000}k',yscale='log',xticks=range(5),xticklabels=LABELS)
        ax.tick_params(axis='x',labelrotation=22)
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('One-step MSE per coordinate')
    axes[-1].legend()
    fig.suptitle('Sampling–identity interaction · mean ± one standard error')
    save(fig,'fig2_interaction.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ident,s,color in [('EMD','data','#145d85'),('LMD','noise','#ae4a22')]:
        line(axes[0],curves[ident,s,'map_mse'],color,ident+' + '+s.title())
    axes[0].set(yscale='log',ylabel='One-step MSE per coordinate',title='Matched anchors · mean ± SE')
    axes[0].legend()
    axes[1].plot(STEPS/1000,[v['ratio_of_means'] for v in contrasts],color='#604571')
    axes[1].axhline(1,color='.4',ls=':')
    axes[1].set(ylabel='LMD Noise / EMD Data',title='Ratio of mean errors',xlim=(0,50))
    for ax in axes: ax.set_xlabel('Cumulative steps (thousands)')
    save(fig,'fig3_matched_support.png')
    cfgs=[(step,ident) for step in (10000,50000) for ident in old.IDENTITIES]
    r,t=pairs.T
    means={k:np.mean(v,axis=0) for k,v in fields.items()}
    norm=PowerNorm(.35,vmin=0,vmax=max(v.max() for k,v in means.items() if k[-1]=='map_error'))
    fig,axes=plt.subplots(4,5,figsize=(11,8.7),layout='constrained',sharex=True,sharey=True)
    for i,(step,ident) in enumerate(cfgs):
        for j,s in enumerate(old.STRATEGIES):
            grid=np.full((11,11),np.nan)
            grid[np.rint(t*10).astype(int),np.rint(r*10).astype(int)]=means[step,ident,s,'map_error']
            ax=axes[i,j]
            im=ax.imshow(grid,origin='lower',extent=(-.05,1.05,-.05,1.05),norm=norm,interpolation='nearest')
            ax.set(xticks=[0,.5,1],yticks=[0,.5,1])
            if i==0:ax.set_title(LABELS[j])
            if j==0:ax.set_ylabel(f'{step//1000}k {ident}\nt (source)')
            if i==3:ax.set_xlabel('r (destination)')
    fig.colorbar(im,ax=axes,label='Map MSE per coordinate',shrink=.8)
    fig.suptitle('Time-domain generalization · eight-seed mean, common color scale')
    save(fig,'fig4_domain.png')
    fig,axes=plt.subplots(4,6,figsize=(12,8),layout='constrained',sharex=True,sharey=True)
    limit=max(3.3,float(max(np.abs(v).max() for v in [truth,*samples.values()])))
    for i,(step,ident) in enumerate(cfgs):
        for j,data in enumerate([samples[step,ident,s] for s in old.STRATEGIES]+[truth]):
            ax=axes[i,j]
            ax.scatter(*data.T,s=.6,alpha=.32,color='#1c6980' if j<5 else '#476347')
            ax.set(aspect='equal',xlim=(-limit,limit),ylim=(-limit,limit))
            if i==0:ax.set_title((LABELS+['True GMM'])[j])
            if j==0:ax.set_ylabel(f'{step//1000}k {ident}')
    fig.suptitle('One-step generation · fixed seed 0, 4,096 samples per panel')
    save(fig,'supp_samples.png')
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for i,(ident,metric,mask,x) in enumerate([('EMD','EMD',r==0,t),('LMD','LMD',t==1,r)]):
        for j,step in enumerate((10000,50000)):
            ax=axes[i,j]
            for k,s in enumerate(old.STRATEGIES):
                ax.plot(x[mask],means[step,ident,s,metric][mask],color=COLORS[k],label=LABELS[k])
            ax.set(yscale='log',title=f'{ident} · {step//1000}k',xlabel='t on r = 0' if i==0 else 'r on t = 1',
                   ylabel='Mean squared residual norm')
        lim=[a.get_ylim() for a in axes[i]]
        for a in axes[i]:a.set_ylim(min(v[0] for v in lim),max(v[1] for v in lim))
    axes[0,1].legend(fontsize=8)
    save(fig,'supp_boundary_residuals.png')
    fig,axes=plt.subplots(2,3,figsize=(12,6.3),layout='constrained',sharex=True,sharey='col')
    for i,ident in enumerate(old.IDENTITIES):
        for j,(metric,label) in enumerate([('sw2','SW2'),('off_mode','Off-mode fraction'),('mode_tv','Mode-frequency TV')]):
            for k,s in enumerate(old.STRATEGIES):
                line(axes[i,j],curves[ident,s,metric],COLORS[k],LABELS[k])
            axes[i,j].set_title(f'{ident} · {label}')
            if i==1:axes[i,j].set_xlabel('Cumulative steps (thousands)')
    axes[0,-1].legend(fontsize=7)
    save(fig,'supp_distribution.png')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--baseline',type=Path,default=old.ROOT)
    parser.add_argument('--reference',type=Path,default=old.REFERENCE)
    a=parser.parse_args()
    torch.set_num_threads(2)
    histories,domains,costs,pairs,fields,samples,truth=audit(a.root,a.baseline,a.reference)
    curves,contrasts=aggregate(a.root,histories,domains,costs)
    figures(a.root,curves,contrasts,pairs,fields,samples,truth)


if __name__=='__main__':
    main()

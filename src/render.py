"""Rebuild the README comparison and self-contained lab from the published checkpoints."""
import base64
import json
from pathlib import Path
from statistics import mean
from verify import ROOT,parameters,predict,reference,expected,rows
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
OUT=ROOT/'docs'
BLUE='#14658C'
RUST='#BA5027'
INK='#182F43'
mpl.rcParams.update({'font.family':'DejaVu Sans','text.color':INK,'axes.labelcolor':INK,'axes.spines.top':False,'axes.spines.right':False})
x,oracle=reference()
errors=expected()
def output(name,k):
    return predict(parameters(name,k),x)

def render():
    fig=plt.figure(figsize=(12,5.15))
    for row,(obj,color) in enumerate([('EMD',BLUE),('LMD',RUST)]):
        for j,strategy in enumerate(['data','beta_left','uniform','beta_right','noise']):
            name=f'10k_{obj}_{strategy}'
            ax=fig.add_axes([.088+j*.181,.492-row*.433,.173,.363])
            ax.set_aspect('equal')
            ax.axis('off')
            ax.set(xlim=(-2.78,2.78),ylim=(-2.78,2.78))
            pred=output(name,0)
            ax.scatter(*pred.T,s=1.65,edgecolors='none',alpha=.42,c=color)
            ang=np.arange(8)*np.pi/4
            for a in ang:
                ax.add_patch(plt.Circle((2*np.cos(a),2*np.sin(a)),.39,color='#40566B',alpha=.66,lw=.9,fill=False))
            if row==0:
                ax.set_title(['Data','Beta-left','Uniform','Beta-right','Noise'][j],fontsize=14,weight='bold',pad=10)
            if j==0:
                ax.text(-.23,.5,obj,ha='center',va='center',transform=ax.transAxes,rotation=90,color=color,fontsize=16,weight='bold')
            ax.text(.5,-.033,f"{errors[name,0]:.5f}",fontsize=12,weight='bold' if j==4*row else 'normal',color=color,transform=ax.transAxes,ha='center',va='top')
    fig.savefig(OUT/'samples.png',dpi=150,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)

def mechanism():
    fig,axes=plt.subplots(1,3,figsize=(13.2,4.2),layout='constrained')
    for ax in axes:
        ax.spines[['left','bottom']].set_color('#B7C3CB')
        ax.tick_params(colors=INK,labelsize=10,length=0,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e0e7eb')
    for k,(i,c) in enumerate([('EMD',BLUE),('LMD',RUST)]):
        a=axes[0]
        for seed in range(8):
            a.plot([0,1],[errors[f'10k_{i}_{v}',seed] for v in ('data','noise')],lw=1,c=c,alpha=.25)
        a.plot([0,1],[mean(errors[f'10k_{i}_{v}',seed] for seed in range(8)) for v in ('data','noise')],lw=2.6,marker='o',color=c,label=i)
        a.set(xticks=[0,1],xticklabels=['Data','Noise'],yscale='log',xlim=(-.17,1.17),ylabel='One-step MSE')
        a.legend(frameon=False,loc='upper center',ncols=2,bbox_to_anchor=(.5,.0),fontsize=10)
        b=axes[1]
        deltas=[errors[f'intervention_{i}_boundary_a010',s]-errors[f'intervention_{i}_interior_a010',s] for s in range(8)]
        b.scatter(np.arange(1,9),deltas,c=c,s=44,label=i,marker=['o','D'][k])
    b.axhline(0,lw=1,color=INK)
    b.set(xticks=range(1,9),xlabel='Seed',ylabel='Matched − Uniform MSE',xticklabels=range(8))
    b.legend(frameon=False,loc='lower left')
    data=rows('cifar10/10k/nfe_per_seed.csv')
    a=axes[2]
    for s,c,label in [('data',BLUE,'Data'),('beta_left','#47957F','Beta-left'),('uniform','#8357A4','Uniform')]:
        v=[mean(float(r['map_mse']) for r in data if r['sampler']==s and r['identity']=='EMD' and int(r['nfe'])==n) for n in [1,2,4,8]]
        a.plot(range(4),v,color=c,marker='o',lw=2,label=label)
    a.set(xticks=range(4),xticklabels=['1','2','4','8'],xlabel='Student calls (NFE)',ylabel='Map MSE')
    a.legend(frameon=False,loc='upper left')
    for a,title in zip(axes,['A   GMM · endpoint reversal','B   GMM · 10% replacement','C   CIFAR-10 · EMD']):
        a.set_title(title,fontsize=13,fontweight='bold',pad=15,loc='left')
    fig.savefig(OUT/'mechanism.png',dpi=145,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)

def lab():
    def encode(arr):
        return base64.b64encode(np.round(arr[:512]*1000).astype('<i2').tobytes()).decode('ascii')
    packed={f'{name}_{k}':[encode(output(name,k)),m] for (name,k),m in errors.items()}
    data={'teacher':encode(oracle),'students':packed}
    html=(Path(__file__).parent/'lab.template').read_text(encoding='utf8')
    (OUT/'lab.html').write_text(html.replace('___DATA___',json.dumps(data,separators=(',',':'))),encoding='utf8')

if __name__=='__main__':
    render()
    mechanism()
    lab()

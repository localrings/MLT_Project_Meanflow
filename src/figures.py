"""Render the README figures from numeric arrays, per-seed tables and model weights."""
from verify import ROOT, parameters, predict, reference, expected, rows, relocation, decomposition
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm

OUT=ROOT/'docs'
COLD, HOT, INK, MUTED='#126798','#C34E24','#132F40','#516B78'
TEAL, PURPLE, GRID='#13806F','#724797','#CFDADF'
BG='#F8FAFA'
LABELS=['Data','Beta-left','Uniform','Beta-right','Noise']
SAMPLERS=['data','beta_left','uniform','beta_right','noise']
mpl.rcParams.update({'font.family':'DejaVu Sans','axes.labelcolor':INK,'text.color':INK,
    'xtick.color':MUTED,'ytick.color':MUTED,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':GRID,'axes.labelsize':11,'font.size':11,'mathtext.fontset':'dejavusans'})

def label(f,x,y,s,size=12,c=INK,b=False,align='left',**kw):
    f.text(x,y,s,fontsize=size,color=c,weight='bold' if b else 'normal',
           ha=align,va='center',**kw)

def line(f,x,y,u,v):
    f.add_artist(Line2D([x,u],[y,v],lw=1,color=GRID,transform=f.transFigure))

def canvas(height,heading,note):
    f=plt.figure(figsize=(13.5,height),facecolor=BG)
    y=1-.37/height
    label(f,.027,y,heading,19,b=True)
    label(f,.972,y,note,11,MUTED,align='right')
    line(f,.027,1-.72/height,.972,1-.72/height)
    return f

def save(f,name):
    f.savefig(OUT/(name+'.png'),dpi=150,facecolor=f.get_facecolor())
    plt.close(f)

def samples():
    x,y=reference()
    f=canvas(6.24,'GMM · One-step samples','10k updates · seed 0')
    for j,title in enumerate(['Teacher']+LABELS):
        label(f,.172+.146*j,.822,title,13,INK,True,'center')
    line(f,.244,.07,.244,.865)
    for k,(obj,color) in enumerate([('EMD',COLD),('LMD',HOT)]):
        cy=.646-.386*k
        label(f,.023,cy+.025,obj,18,color,True)
        for j,sampler in enumerate([None]+SAMPLERS):
            cx=.172+.146*j
            a=f.add_axes([cx-.069,cy-.143,.138,.286],aspect='equal')
            a.set(xlim=(-2.9,2.9),ylim=(-2.9,2.9))
            a.axis('off')
            points=predict(parameters(f'10k_{obj}_{sampler}',0),x) if j else y
            col=color if j else '#495C69'
            for theta in np.arange(8)*np.pi/4:
                a.add_patch(Circle(2*np.array([np.cos(theta),np.sin(theta)]),.40,ec='#879DA7',lw=.9,fc='white'))
            a.scatter(*points.T,s=1.35,alpha=.43,c=col,edgecolors='none')
            error=np.mean((points-y)**2,dtype=np.float64)
            label(f,cx,cy-.171,f'{error:.5f}' if j else 'RK4 reference',12 if j else 10,
                  col,False,'center')
    save(f,'samples')

SAMPLER_COLORS = ['#116887', '#39806A', '#655696', '#BD652B', '#A64063']
MARKERS = ['o', 's', 'D', '^', 'v']


def comparison_canvas(rows, columns, width, height):
    fig, axes = plt.subplots(rows, columns, figsize=(width, height), layout='constrained',
                             facecolor=BG, squeeze=False)
    for ax in axes.flat:
        ax.set_facecolor(BG)
    return fig, axes


def export(fig, name, pdf_dir):
    if pdf_dir is not None:
        pdf_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf_dir / f'{name}.pdf', bbox_inches='tight', pad_inches=.08)
    fig.savefig(OUT / f'{name}.png', dpi=145, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)


def geometry(pdf_dir):
    fig, axes = comparison_canvas(1, 3, 12.1, 3.6)
    ax, slide, path = axes[0]
    fig.suptitle('Sampling design and error propagation', fontsize=17, weight='bold')
    s = np.linspace(0, 1, 201)
    for k, values in [(1, 5*(1-s)**4), (2, np.ones_like(s)), (3, 5*s**4)]:
        ax.plot(s, values, color=SAMPLER_COLORS[k], label=LABELS[k], lw=2.3)
    for k, x in [(0, 0), (4, 1)]:
        ax.annotate('', (x, 5.38), (x, 0), arrowprops=dict(arrowstyle='-|>', color=SAMPLER_COLORS[k], lw=2))
        ax.text(x + (.035 if k == 0 else -.035), 5.32, LABELS[k]+' atom', color=SAMPLER_COLORS[k],
                ha='left' if k == 0 else 'right', va='bottom', fontsize=10)
    ax.set(xlabel='Normalised location  $s$', ylabel='Continuous density', xlim=(-.05, 1.05),
           ylim=(0,6.05), title='A   Location distributions')
    ax.legend(frameon=False, fontsize=9, loc='center', bbox_to_anchor=(.5, .55))
    for panel, title in [(slide, 'B   Fixed duration'), (path, 'C   Target $(a,b)$')]:
        panel.add_patch(Polygon([[0,0],[0,1],[1,1]], fc='#E7EFF2', ec='#91A6AD'))
        panel.set(xlim=(-.035,1.05), ylim=(-.035,1.05), xlabel='Destination  $r$', ylabel='Source  $t$',
                  title=title, aspect='equal', xticks=[0,1], yticks=[0,1])
    slide.plot([0,.6], [.4,1], ls='--', color=TEAL, lw=2.2)
    for k, x in enumerate(np.linspace(0,.6,5)):
        slide.scatter(x,x+.4,s=48,color=SAMPLER_COLORS[k],edgecolor='white',zorder=3)
    slide.text(.37,.56,r'$\Delta=0.4$', color=TEAL,rotation=45)
    a,b = .23,.8
    path.annotate('', (a,b), (a,a), arrowprops=dict(arrowstyle='-|>',lw=3,color=COLD))
    path.annotate('', (a,b), (b,b), arrowprops=dict(arrowstyle='-|>',lw=3,color=HOT))
    path.scatter(a,b,s=42,color=INK,zorder=5)
    path.annotate('$(a,b)$', (a,b), xytext=(-3,8), textcoords='offset points', ha='right')
    path.text(a+.038,.46,'EMD  $r=a$',color=COLD,fontsize=10)
    path.text(.53,.69,'LMD  $t=b$',color=HOT,fontsize=10)
    export(fig,'geometry',pdf_dir)


def images(pdf_dir):
    with np.load(ROOT/'data/cifar10_reference.npz',allow_pickle=False) as ref:
        oracle=ref['oracle']
    raw=rows('cifar10/10k/nfe_per_seed.csv')
    scores={(r['identity'],r['sampler']): float(r['map_mse']) for r in raw if r['seed']=='0' and r['nfe']=='1'}
    fig, axes = comparison_canvas(2,6,12.3,5.2)
    fig.suptitle('CIFAR-10 · Shared noise',fontsize=17,weight='bold')
    with np.load(ROOT/'data/cifar10_preview.npz',allow_pickle=False) as archive:
        for i, objective in enumerate(('EMD','LMD')):
            for j, sampler in enumerate([None]+SAMPLERS):
                ax=axes[i,j]
                arr=archive[f'{objective}_{sampler}'] if sampler else oracle
                assert arr.shape[1:] == (3,32,32) and len(arr)>=4
                tiles=np.clip((arr[:4].transpose(0,2,3,1)+1)/2,0,1)
                mosaic=np.ones((65,65,3))
                for k, tile in enumerate(tiles):
                    r,c=divmod(k,2)
                    mosaic[r*33:r*33+32,c*33:c*33+32]=tile
                ax.imshow(mosaic,interpolation='nearest')
                ax.set(xticks=[],yticks=[])
                for spine in ax.spines.values(): spine.set_visible(False)
                if i==0: ax.set_title((['Teacher']+LABELS)[j],fontsize=12)
                if j==0: ax.set_ylabel(objective,weight='bold')
                ax.set_xlabel(f"{scores[objective,sampler]:.5f}" if sampler else 'RK4 reference',fontsize=10)
    export(fig,'cifar10',pdf_dir)


def sampling(pdf_dir):
    fig, axes = comparison_canvas(1,2,10.2,4.1)
    fig.suptitle('One-step map error',fontsize=17,weight='bold')
    gmm=expected()
    image={(r['identity'],r['sampler'],int(r['seed'])):float(r['map_mse'])
           for r in rows('cifar10/10k/nfe_per_seed.csv') if r['nfe']=='1'}
    for ax,dataset,n in zip(axes[0],('GMM','CIFAR-10'),(8,3)):
        for objective,color,marker in [('EMD',COLD,'o'),('LMD',HOT,'D')]:
            v=1000*np.array([[gmm[f'10k_{objective}_{s}',k] if dataset=='GMM' else image[objective,s,k]
                              for s in SAMPLERS] for k in range(n)])
            ax.plot(range(5),v.T,color=color,alpha=.20,lw=.8)
            ax.plot(range(5),v.mean(axis=0),color=color,marker=marker,lw=2.4,label=objective)
        ax.set(yscale='log',ylim=(5,2300),xticks=range(5),xticklabels=LABELS,title=dataset)
        ax.tick_params(axis='x',labelsize=9)
        ax.grid(axis='y',which='major',alpha=.35)
    axes[0,0].set_ylabel(r'Map MSE $\times 10^3$')
    axes[0,1].legend(frameon=False,loc='lower right')
    export(fig,'sampling_comparison',pdf_dir)


def targets(pdf_dir):
    fig, axes = comparison_canvas(1,2,10.6,3.65)
    fig.suptitle('Moving the target interval',fontsize=17,weight='bold')
    paths=('R1','R2','R3','T1','T2','T3')
    table=relocation(10000)
    matrices=[1000*np.array([[table[i,t,p].mean() for p in paths] for t in range(1,4)])
              for i in ('EMD','LMD')]
    norm=LogNorm(min(a.min() for a in matrices),max(a.max() for a in matrices))
    for ax, values, obj in zip(axes[0],matrices,('EMD','LMD')):
        heat=ax.imshow(values,cmap='cividis',norm=norm,aspect='auto')
        for (r,c),value in np.ndenumerate(values):
            ax.text(c,r,f'{value:.1f}',ha='center',va='center',
                    color='white' if norm(value)<.61 else '#162638',fontsize=10)
        for r,c in enumerate(values.argmin(axis=1)):
            ax.add_patch(Rectangle((c-.48,r-.48),.96,.96,fill=False,ec='#39E692',lw=2.6))
        ax.set(title=obj,xticks=range(6),xticklabels=paths,yticks=range(3),
               yticklabels=['(0.1, 0.7)','(0.2, 0.8)','(0.3, 0.9)'],xlabel='Training path')
    axes[0,0].set_ylabel('Target interval')
    fig.colorbar(heat,ax=list(axes.flat),label=r'Mean Map MSE $\times 10^3$',shrink=.82)
    export(fig,'target_relocation',pdf_dir)


def intervention(pdf_dir):
    fig, axes = comparison_canvas(2,2,10.3,7.2)
    fig.suptitle('Reallocation and error decomposition',fontsize=17,weight='bold')
    table=rows('gmm/intervention.csv')
    index={(r['identity'],r['family'],int(r['alpha_percent']),int(r['seed'])): r for r in table}
    doses=(5,10,20,50,100)
    for j,(objective,color) in enumerate([('EMD',COLD),('LMD',HOT)]):
        ax=axes[0,j]
        delta=np.array([[float(index[objective,'boundary',a,k]['map_mse_per_coordinate'])-
                         float(index[objective,'interior',a,k]['map_mse_per_coordinate'])
                         for k in range(8)] for a in doses])
        half=2.3646242515927844*delta.std(axis=1,ddof=1)/np.sqrt(8)
        ax.errorbar(range(len(doses)),delta.mean(axis=1),yerr=half,color=color,fmt='o-',capsize=4)
        ax.axhline(0,color=MUTED,lw=.8)
        ax.set(title=f"{'AB'[j]}   {objective}",ylabel='Matched − Uniform MSE',
               xlabel='Replacement share',xticks=range(len(doses)),xticklabels=[f'{d}%' for d in doses])
    d=decomposition()
    x=np.arange(8)
    ax, stack = axes[1]
    ax.bar(x,d['B'],color=HOT,alpha=.85)
    ax.axhline(0,color=MUTED,lw=.8)
    ax.set(title='C   LMD boundary energy',ylabel=r'$\Delta B_L$',xlabel='Training seed',xticks=x)
    up,down=np.zeros(8),np.zeros(8)
    for key,label_,color in [('U2',r'$\Delta E\|U\|^2$',COLD),('V2',r'$\Delta E\|V\|^2$',HOT),
                              ('cross',r'$2\Delta E\langle U,V\rangle$',PURPLE)]:
        v=d[key]
        stack.bar(x,v,bottom=np.where(v>=0,up,down),color=color,label=label_)
        up+=np.maximum(v,0)
        down+=np.minimum(v,0)
    stack.scatter(x,d['M'],label=r'$\Delta M$',marker='D',color=INK,s=23,zorder=4)
    stack.axhline(0,color=MUTED,lw=.8)
    stack.set(title='D   LMD error terms',ylabel='Per-coordinate change',xlabel='Training seed',xticks=x)
    stack.legend(frameon=False,fontsize=8,ncol=2)
    export(fig,'mechanism',pdf_dir)


def inference(pdf_dir):
    fig,axes=comparison_canvas(2,2,10.3,6.75)
    fig.suptitle('CIFAR-10 · Inference budget',fontsize=17,weight='bold')
    data=rows('cifar10/10k/nfe_per_seed.csv')
    index={(r['identity'],r['sampler'],int(r['seed']),int(r['nfe'])):r for r in data}
    assert len(data)==len(index)==120
    for i, objective in enumerate(('EMD','LMD')):
        for j,(metric,title) in enumerate([('map_mse','Map MSE'),('fid_real','FID-5K')]):
            ax=axes[i,j]
            for s,l,color,marker in zip(SAMPLERS,LABELS,SAMPLER_COLORS,MARKERS):
                v=[np.mean([float(index[objective,s,k,n][metric]) for k in range(3)]) for n in (1,2,4,8)]
                ax.plot(range(4),v,color=color,marker=marker,lw=1.9,label=l)
            ax.set(title=f'{objective} · {title}', xticks=range(4),xticklabels=[1,2,4,8])
            if i==1: ax.set_xlabel('Student evaluations (NFE)')
            ax.grid(axis='y',alpha=.27)
    axes[0,1].legend(frameon=False,fontsize=9,ncol=2,loc='best')
    export(fig,'inference_budget',pdf_dir)


def render_figures(pdf_dir=None, include_samples=True):
    if include_samples:
        samples()
    for render in (geometry, sampling, images, targets, intervention, inference):
        render(pdf_dir)


if __name__=='__main__':
    render_figures()

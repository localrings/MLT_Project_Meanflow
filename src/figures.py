"""Render the README figures from numeric arrays, per-seed tables and model weights."""
from statistics import mean
from verify import ROOT, parameters, predict, reference, expected, rows
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle
from matplotlib.lines import Line2D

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
    f=canvas(6.24,'One step from noise to eight modes','GMM    /    10,000 updates    /    seed 0')
    for j,title in enumerate(['Teacher']+LABELS):
        label(f,.172+.146*j,.822,title,13,INK,True,'center')
    line(f,.244,.07,.244,.865)
    for k,(obj,color) in enumerate([('EMD',COLD),('LMD',HOT)]):
        cy=.646-.386*k
        label(f,.023,cy+.025,obj,18,color,True)
        label(f,.023,cy-.023,['Eulerian','Lagrangian'][k],10,MUTED)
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
            match=j==(1 if k==0 else 5)
            if match:
                f.add_artist(Rectangle((cx-.068,cy-.203),.136,.357,facecolor=['#E5F2F9','#FDECE5'][k],
                    edgecolor=color,lw=1,transform=f.transFigure,zorder=-1))
            error=np.mean((points-y)**2,dtype=np.float64)
            label(f,cx,cy-.171,f'{error:.5f}' if j else 'RK4 reference',12 if j else 10,
                  col,match,'center')
    save(f,'samples')

def method():
    f=canvas(4.6,'Which time pairs control the one-step error?',r'Noise  $t=1$    →    Data  $r=0$')
    for j,(title,col) in enumerate([('Slide the interval',TEAL),('EMD  ·  Fix the destination',COLD),('LMD  ·  Fix the source',HOT)]):
        cx=.178+.323*j
        label(f,cx,.755,title,13,col,True,'center')
        if j:line(f,cx-.162,.09,cx-.162,.79)
        a=f.add_axes([cx-.125,.175,.25,.508],aspect='equal')
        a.set(xlim=(-.15,1.17),ylim=(-.14,1.14))
        a.axis('off')
        a.add_patch(Polygon([[0,0],[0,1],[1,1]],fc='#E8EFF1',ec='#8AA1AF',lw=1.3))
        a.text(.59,.41,'r = t',color=MUTED,ha='center',rotation=45,fontsize=10)
        a.text(-.12,.54,'t',fontsize=14,style='italic',ha='center')
        a.text(.5,1.055,'r',fontsize=14,style='italic',ha='center')
        for x,y,txt in [(0,0,'(0, 0)'),(1,1,'(1, 1)'),(0,1,'(0, 1)')]:
            a.plot(x,y,'o',ms=5,c=INK)
            a.annotate(txt,(x,y),xytext=(0,8 if y else -15),ha='center',textcoords='offset points',fontsize=10)
        if j==0:
            a.plot([0,.6],[.4,1],ls='--',color=col,lw=2)
            for s in [0,.25,.5,.75,1]:
                a.plot(.6*s,.4+.6*s,'o',ms=7,c=col,mec='white')
            a.text(.065,.37,'Data',fontsize=10,c=col)
            a.text(.69,.89,'Noise',fontsize=10,c=col)
        else:
            start=(0,0) if j==1 else (1,1)
            a.annotate('',(0,1),start,arrowprops=dict(arrowstyle='-|>',lw=3.4,color=col,mutation_scale=17,shrinkB=2))
            a.scatter([0],[1],s=66,fc='white',ec=col,lw=2,zorder=4)
            a.text(.107,.76 if j==1 else .82,'r = 0' if j==1 else 't = 1',color=col,weight='bold',fontsize=13)
        label(f,cx,.082,['Same length, different positions','Follow the teacher toward noise','Move the endpoint toward data'][j],11,MUTED,align='center')
    save(f,'geometry')

def images():
    f=canvas(6.6,'Five students on the same noise','CIFAR-10    /    one step    /    seed 0')
    with np.load(ROOT/'data/cifar10_reference.npz',allow_pickle=False) as ref:
        oracle=ref['oracle'][:16]
    with np.load(ROOT/'data/cifar10_preview.npz',allow_pickle=False) as archive:
        table=dict(archive)
    first=0
    for j in range(8):
        label(f,.235+.084*j,.842,f'{first+j+1:02}',10,MUTED,align='center')
    label(f,.028,.842,'Model',11,MUTED)
    label(f,.964,.842,'Map MSE',11,MUTED,align='right')
    raw=rows('cifar10/10k/nfe_per_seed.csv')
    for i,(name,s) in enumerate([('Teacher',None),('EMD','data'),('EMD','beta_left'),('EMD','noise'),('LMD','data'),('LMD','noise')]):
        cy=.764-.128*i
        col={'EMD':COLD,'LMD':HOT}.get(name,INK)
        label(f,.028,cy,name,12,col,True)
        label(f,.096,cy,LABELS[SAMPLERS.index(s)] if s else 'RK4',11,INK)
        pred=table[name+'_'+s] if s else oracle
        for j in range(8):
            a=f.add_axes([.235+.084*j-.028,cy-.057,.056,.114])
            a.imshow(np.clip((pred[first+j].transpose(1,2,0)+1)/2,0,1),interpolation='nearest')
            a.axis('off')
        err=next(float(r['map_mse']) for r in raw if r['identity']==name and r['sampler']==s and r['seed']=='0' and r['nfe']=='1') if s else None
        label(f,.964,cy,'—' if err is None else f'{err:.5f}',12,col,True,'right')
        if i in (0,3):line(f,.028,cy-.064,.97,cy-.064)
    save(f,'cifar10')

def stats():
    f=canvas(5.16,'When does the preferred sampler change?','Coordinate MSE    /    lower is better')
    errors=expected()
    data=rows('cifar10/10k/nfe_per_seed.csv')
    axes=[]
    for j,(name,sub) in enumerate([('A    Endpoint reversal','GMM  ·  8 paired seeds  ·  log scale'),
            ('B    Boundary reallocation','GMM  ·  matched minus uniform'),
            ('C    Inference budget','CIFAR-10  ·  EMD  ·  3 seeds')]):
        x=.026+.328*j
        label(f,x,.778,name,13,INK,True)
        label(f,x,.718,sub,10,MUTED)
        a=f.add_axes([x+.049,.165,.236,.489])
        axes.append(a)
        a.set_facecolor(BG)
        a.tick_params(length=0,pad=6,labelsize=10)
        a.set_axisbelow(True)
        a.grid(axis='y',color=GRID,linewidth=.8)
        a.spines['left'].set_visible(False)
    a,b,c=axes
    for j,(obj,col) in enumerate([('EMD',COLD),('LMD',HOT)]):
        v=np.array([[errors[f'10k_{obj}_{s}',seed] for s in ('data','noise')] for seed in range(8)])
        a.plot([0,1],v.T,c=col,alpha=.17,lw=1.2)
        a.plot([0,1],v.mean(0),c=col,marker=['o','D'][j],ms=7,lw=2.7,label=obj)
        for k,m in enumerate(v.mean(0)):
            a.annotate(f'{m:.3f}',(k,m),xytext=(0,10 if m>.1 else -18),textcoords='offset points',ha='center',color=col,weight='bold',fontsize=10)
        delta=np.array([[errors[f'intervention_{obj}_boundary_a{d:03}',k]-errors[f'intervention_{obj}_interior_a{d:03}',k] for k in range(8)] for d in [5,10,20,50]])
        b.errorbar(np.arange(4)+(-.09 if j==0 else .09),delta.mean(1),yerr=2.36462425*delta.std(axis=1,ddof=1)/np.sqrt(8),
                 capsize=3,fmt=['o','D'][j],ms=6,lw=1.8,color=col)
    a.set(yscale='log',ylim=(.003,3),xlim=(-.21,1.21),xticks=[0,1],xticklabels=['Data','Noise'])
    a.tick_params(which='minor',length=0)
    a.legend(frameon=False,loc='center',ncol=2,fontsize=10,bbox_to_anchor=(.5,-.235),handlelength=1.4)
    b.axhline(0,lw=1.2,c='#59717E')
    b.set(xticks=range(4),xticklabels=['5%','10%','20%','50%'],xlim=(-.45,3.45))
    b.set_xlabel('Replacement share  ·  95% CI',labelpad=11,fontsize=10)
    for j,(s,col) in enumerate(zip(SAMPLERS[:3],[COLD,TEAL,PURPLE])):
        v=[mean(float(r['map_mse']) for r in data if r['sampler']==s and r['identity']=='EMD' and int(r['nfe'])==n) for n in (1,2,4,8)]
        c.plot(range(4),v,c=col,marker=['o','s','^'][j],lw=2,ms=6)
        c.text(3.14,v[-1],LABELS[j],color=col,va='center',fontsize=10,weight='bold')
    c.set(xticks=range(4),xticklabels=['1','2','4','8'],xlim=(-.15,4.26),ylim=(.021,.064))
    c.set_xlabel('Student calls',labelpad=11,fontsize=10)
    save(f,'mechanism')

if __name__=='__main__':
    samples()
    method()
    images()
    stats()

"""Run with Python 3, numpy and matplotlib in the source directory."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
root=Path(__file__).resolve().parent
def read(name):
    directory = root.parents[1]/'results'
    if name in ('history_coordinate','per_seed'):
        path = directory/'gmm'/('intervention.csv' if name=='per_seed' else 'history_coordinate.csv')
    else:
        path = directory/'cifar10'/'10k'/f'{name}.csv'
    with path.open() as f:
        return list(csv.DictReader(f))
def vals(rows,key,**q):
    a=[float(x[key]) for x in rows if all(x[k]==str(v) for k,v in q.items())]
    assert a and np.all(np.isfinite(a)),(key,q)
    return np.array(a)
g=read('history_coordinate')
b=read('per_seed')
c=read('per_seed_30')
h=read('grid_per_seed')
res=read('boundary_integrals_per_seed')
quad=read('emd_characteristic_per_seed')
assert [len(x) for x in [g,b,c,h,res,quad]]==[4000,192,30,1980,120,75]
ids=['EMD','LMD']
samp=['data','beta_left','uniform','beta_right','noise']
labels=['Data','Beta-left','Uniform','Beta-right','Noise']
E,L='#18658b','#b34f27'
ink='#1b2a3d'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
 'axes.spines.right':False,'axes.labelcolor':ink,'axes.edgecolor':'#8999aa','text.color':ink,
 'xtick.color':ink,'ytick.color':ink,'axes.titlesize':11,'axes.titleweight':'bold',
 'axes.axisbelow':True,'pdf.fonttype':42,'xtick.major.size':3,'ytick.major.size':3,
 'legend.frameon':False,'axes.grid':True,'grid.color':'#e0e5eb','grid.linewidth':0.6})
def save(fig,name):
    fig.savefig(root/'figures'/f'{name}.pdf',bbox_inches='tight',pad_inches=0.045)
    plt.close(fig)
def ci(x):
    e={3:4.302653,8:2.364624}[len(x)]*x.std(ddof=1)/np.sqrt(len(x))
    return np.round([x.mean(),x.mean()-e,x.mean()+e],6)
def pairs(rows,k,st,**q):
    dif=[]
    for i in ids:
        a=np.array([[vals(rows,k,identity=i,seed=j,**{st:s},**q).item() for j in range(8 if rows is g else 3)] for s in ['data','noise']])
        dif.append(a[1]-a[0])
    return dif[0]-dif[1],int(((dif[0]>0)&(dif[1]<0)).sum())
for j in range(1,51):
    a,count=pairs(g,'map_mse','strategy',step=j*1000)
    assert count==(7 if j==1 else 8)
    if j in [10,50]:print(j,ci(a))
print('GMM change',ci(a-pairs(g,'map_mse','strategy',step=10000)[0]))
for k in ['map_mse_5k','map_mse_10k','fid5k_at_5k','fid5k_at_10k']:
    a,count=pairs(c,k,'sampler')
    print(k,ci(a),count)
for t in [40,640]:
    a=vals(quad,'relative_l2',intervals=t)*100
    print(t,a.min(),a.max())
for i in ids:
    for k in ['map_mse_per_coordinate','boundary_residual_energy','sw2']:
        a=np.array([[vals(b,k,alpha_percent=10,identity=i,family=f,seed=j).item() for j in range(8)] for f in ['boundary','interior']])
        print(i,k,a.mean(1),ci(a[0]-a[1]),sum(a[0]<a[1]))
for i,field,edge in [('EMD','eulerian','data'),('LMD','lagrangian','noise')]:
    z=np.array([(vals(res,'integrated_sq',identity=i,sampler=s,field=field,side=edge,seed=k).item(),
                 vals(c,'map_mse_10k',identity=i,sampler=s,seed=k).item())
                for s in samp for k in range(3)])
    print(i, 'Spearman',np.corrcoef(z.argsort(0).argsort(0).T)[0,1])
    print('edge means',z[:,0].reshape(5,3).mean(1))

# Fixed page-width vector artwork. All labels are set in points.
mpl.rcParams.update({'font.family':['Times New Roman','STIXGeneral'],'mathtext.fontset':'stix',
    'axes.grid':False,'axes.linewidth':.55,'axes.spines.left':False,'axes.spines.bottom':False,
    'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':0,'ytick.major.size':0,
    'xtick.labelsize':11,'ytick.labelsize':10.8,'font.size':11.4,'lines.solid_capstyle':'round',
    'pdf.fonttype':42})
muted='#506176'
rule='#d7dfe5'
violet='#735589'
def label(ax,x,y,txt,c=ink,fs=10,weight='normal',**kw):
    opts={'va':'center','ha':'center','clip_on':False}
    opts.update(kw)
    ax.text(x,y,txt,color=c,fontsize=fs,weight=weight,**opts)
tables = [
    np.array([[vals(records, metric, identity=identity, seed=seed,
                    **{key: sampler}, **filters).item() for sampler in samp] for seed in range(n)])
    for records, metric, key, n, filters in (
        (g, 'map_mse', 'strategy', 8, {'step': 10000}),
        (c, 'map_mse_10k', 'sampler', 3, {}),
    )
    for identity in ids
]

def cell(a,best):
    text=f'{1000*a.mean():.2f}'+r'\pm'+f'{1000*a.std(ddof=1):.2f}'
    return '$'+(r'\boldsymbol{'+text+'}' if best else text)+'$'
out=[]
for j,lab in enumerate(labels):
    out.append(lab+' & '+' & '.join(cell(t[:,j],j==np.argmin(t.mean(axis=0))) for t in tables)+r' \\')
(root/'means.tex').write_text('\n'.join(out)+'\n',encoding='utf8')
# Contrast ratios use the 256-path grid for both numerator and denominator.
fig=plt.figure(figsize=(7.1,2.90))
cm=LinearSegmentedColormap.from_list('contrast',['#005754','#32978b','#a3d7ca','#faf9f4','#d2c1df','#956baf','#59267e'],N=257)
norm=Normalize(vmin=-3,vmax=3)
for j,(ident,anchor,beta,name) in enumerate([('EMD','data','beta_left','Beta-left / Data'),
                                              ('LMD','noise','beta_right','Beta-right / Noise')]):
    ax=fig.add_axes([.065+.387*j,.146,.306,.713])
    mat=np.full((11,11),np.nan)
    for y in range(1,11):
        for x in range(y):
            values=[vals(h,'map_mse',identity=ident,sampler=s,r=x/10,t=y/10) for s in [anchor,beta]]
            assert all(len(w)==3 for w in values)
            mat[y,x]=np.log2(values[1].mean()/values[0].mean())
    assert np.nanmax(abs(mat))<3
    print(ident,'interior Beta wins',np.sum(mat[1:10,1:10]<0),
          'matched boundary ratios',2**(mat[1:,0] if j==0 else mat[-1,:-1]))
    pic=ax.pcolormesh(np.arange(12)-.5,np.arange(12)-.5,mat,cmap=cm,norm=norm,edgecolors='white',linewidth=.37)
    ax.set(xlim=(-.5,10.5),ylim=(-.5,10.5),aspect='equal')
    ax.set_xticks([0,5,10],['0','0.5','1']);ax.set_yticks([0,5,10],['0','0.5','1'])
    ax.tick_params(pad=4)
    ax.set_title(['(a)  ','(b)  '][j]+ident+',  '+name,fontsize=11.9,weight='normal',pad=10)
    ax.set_xlabel('Destination time  $r$',labelpad=2)
    if not j:ax.set_ylabel('Source time  $t$',labelpad=2)
    ax.plot([-.45,10.45],[-.45,10.45],color='#c7cdd4',lw=.62)
    ax.add_patch(mpl.patches.Rectangle((-.46,9.54),.92,.92,fc='none',ec=ink,lw=.9,clip_on=False))
barax=fig.add_axes([.823,.248,.021,.506])
bar=fig.colorbar(pic,cax=barax,ticks=[-3,-2,-1,0,1,2,3])
bar.set_ticklabels(['1/8','1/4','1/2','1','2','4','8'])
bar.outline.set_visible(False)
barax.tick_params(labelsize=10.4,pad=5)
barax.set_ylabel('MSE ratio  (Beta / boundary)',fontsize=11.5,labelpad=9)
save(fig,'triangle')

# One-step distributions, independently checked against the training evaluations.
one=[x for x in read('nfe_per_seed') if x['nfe']=='1']
assert len(one)==30
for row in one:
    q={k:row[k] for k in ('identity','sampler','seed')}
    for a,bkey in [('map_mse','map_mse_10k'),('fid_real','fid5k_at_10k')]:
        assert np.isclose(float(row[a]),vals(c,bkey,**q).item(),atol=0,rtol=2e-5)
def col(ident,s,k):
    return np.array([vals(one,k,identity=ident,sampler=s,seed=j).item() for j in range(3)])
with (root/'quality.tex').open('w',encoding='ascii') as out:
    for name,s in zip(labels,samp):
        cells=[name]
        for ident in ids:
            for key,scale,digits in [('pixel_mse',1000,2),('fid_real',1,2)]:
                a=scale*col(ident,s,key)
                win=a.mean()==min((scale*col(ident,sp,key)).mean() for sp in samp)
                body=rf'{a.mean():.{digits}f}\pm{a.std(ddof=1):.{digits}f}'
                cells.append('$'+(r'\boldsymbol{'+body+'}' if win else body)+'$')
        print(' & '.join(cells)+r' \\',file=out)
for key in ['map_mse','pixel_mse','fid_real']:
    d=col('EMD','beta_left',key)-col('EMD','data',key)
    print('EMD Beta-left minus Data',key,ci(d),d)
print('Teacher FID',read('teacher_reference')[0]['teacher_fid5k'])
for key in ['boundary_residual_net_mse','map_mse_per_coordinate']:
    w=np.array([[vals(b,key,identity='LMD',alpha_percent=10,seed=j,family=f).item()
        for j in range(8)] for f in ['boundary','interior']])
    print('LMD 10 percent',key,w.mean(1),ci(w[0]-w[1]),sum(w[0]<w[1]))
    if key=='map_mse_per_coordinate':
        print('LMD median paired difference',np.median(w[0]-w[1]),'differences',w[0]-w[1])
for ident,anchor,beta in [('EMD','data','beta_left'),('LMD','noise','beta_right')]:
    values=np.array([[vals(read('nfe_per_seed'),'map_mse',identity=ident,sampler=s,seed=j,nfe=2).item()
                      for j in range(3)] for s in (anchor,beta)])
    print(ident,'two-step means, paired Beta minus anchor',values.mean(1),ci(values[1]-values[0]))
    assert np.all((values[1]<values[0])==(ident=='EMD'))
    interior=lambda s: np.mean([float(x['map_mse']) for x in h if x['identity']==ident and
                                x['sampler']==s and 0<float(x['r'])<float(x['t'])<1])
    print(ident,'interior means',interior(anchor),interior(beta))

# Within-objective comparisons on the common one-step and two-step input set.
nfe=read('nfe_per_seed')
with (root/'scope.tex').open('w',encoding='ascii') as out:
    for ident,locs in [('EMD',['data','beta_left']),('LMD',['noise','beta_right'])]:
        if ident=='LMD':print(r'\midrule',file=out)
        scores=[]
        for loc in locs:
            grid=[float(r['map_mse']) for r in h if r['identity']==ident and
                  r['sampler']==loc and 0<float(r['r'])<float(r['t'])<1]
            assert len(grid)==108
            scores.append([vals(c,'map_mse_10k',identity=ident,sampler=loc).mean(),
                           np.mean(grid),vals(nfe,'map_mse',identity=ident,sampler=loc,nfe=2).mean()])
        scores=np.array(scores)*1000
        for j,loc in enumerate(locs):
            cells=[ident if j==0 else '',labels[samp.index(loc)]]
            for val,minimum in zip(scores[j],scores.min(0)):
                cells.append((r'\textbf{%.2f}' if val==minimum else '%.2f')%val)
            print(' & '.join(cells)+r' \\',file=out)


# Use the same data, palettes, and statistics in the report and on the repository home page.
if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(root.parents[1] / 'src'))
    from figures import render_figures

    render_figures(root / 'figures', include_samples=False)

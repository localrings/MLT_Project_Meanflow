"""Re-evaluate released students and reproduce the two paired tests on CPU."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import mean, stdev
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
def rows(file):
    with (ROOT / 'results' / file).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def parameters(name, seed):
    if not 0 <= seed < 8:
        raise ValueError('Seed must be in 0..7')
    with np.load(ROOT / 'models' / (name + '.npz'), allow_pickle=False) as a:
        return {k: a[k][seed] for k in a.files}

def predict(params, x, nfe=1):
    """MeanFlow student in NumPy, with the same time features as toy.MeanFlow."""
    if nfe < 1:
        raise ValueError('NFE must be positive')
    z = x.astype(np.float32, copy=True)
    for i in range(nfe):
        ts = np.array([1-i/nfe, 1/nfe], dtype=np.float32)
        phase = (ts[:, None] * params['freq']).ravel()
        u = np.concatenate([ts,np.sin(phase),np.cos(phase)])
        h = np.concatenate([z,np.broadcast_to(u,(len(z),len(u)))],axis=1)
        for j in (0,2,4,6):
            h = h @ params[f'net.{j}.weight'].T + params[f'net.{j}.bias']
            if j != 6:
                h /= 1 + np.exp(np.minimum(-h, 85))
        z -= h/nfe
    return z

def reference():
    with np.load(ROOT/'data/reference.npz',allow_pickle=False) as f:
        return f['noise'],f['oracle']

def expected():
    table={}
    for r in rows('gmm/history_coordinate.csv'):
        step=int(r['step'])
        if step in (10000,50000):
            key=(f"{step//1000}k_{r['identity']}_{r['strategy']}",int(r['seed']))
            table[key]=float(r['map_mse'])
    for r in rows('gmm/intervention.csv'):
        a=int(r['alpha_percent'])
        if a in (5,10,20,50):
            key=(f"intervention_{r['identity']}_{r['family']}_a{a:03d}",int(r['seed']))
            table[key]=float(r['map_mse_per_coordinate'])
    assert len(table)==288
    return table

def summary(values):
    n=len(values)
    half={8:2.3646242515927844,3:4.302652729696142}[n]*stdev(values)/np.sqrt(n)
    return f'{mean(values):+.5f} [{mean(values)-half:+.5f}, {mean(values)+half:+.5f}]'

def report():
    table=expected()
    for label,n in [('10k',8),('50k',8),('CIFAR-10',3)]:
        if n==8:
            d={(i,b,k):table[f'{label}_{i}_{b}',k] for i in ('EMD','LMD') for b in ('data','noise') for k in range(n)}
        else:
            im=rows('cifar10/10k/nfe_per_seed.csv')
            assert len(im)==120
            d={(r['identity'],r['sampler'],int(r['seed'])):float(r['map_mse']) for r in im if int(r['nfe'])==1}
        e,l=[[d[i,'noise',k]-d[i,'data',k] for k in range(n)] for i in ('EMD','LMD')]
        print(label,'reversal',sum(a>0>b for a,b in zip(e,l)),'/',n,'interaction',summary([a-b for a,b in zip(e,l)]))
    for ident in ('EMD','LMD'):
        m,u=[[table[f'intervention_{ident}_{arm}_a010',k] for k in range(8)] for arm in ('boundary','interior')]
        print(ident,'10% reallocation',summary([a-b for a,b in zip(m,u)]),'improved',sum(a<b for a,b in zip(m,u)),'/ 8')
    for budget in ('5k','10k'):
        im=rows(f'cifar10/{budget}/nfe_per_seed.csv')
        assert len(im)==len({(r['identity'],r['sampler'],r['seed'],r['nfe']) for r in im})==120
        for k in (1,2,4,8):
            v=[r for r in im if r['identity']=='EMD' and int(r['nfe'])==k]
            m={s:mean(float(r['map_mse']) for r in v if r['sampler']==s) for s in ('data','beta_left','uniform','beta_right','noise')}
            print('CIFAR EMD',budget,'NFE',k,'lowest MSE',min(m,key=m.get),f'{min(m.values()):.5f}')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--all',action='store_true',help='check all 288 checkpoints instead of four')
    args=p.parse_args()
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Checksum mismatch: '+name)
    x,y=reference()
    assert x.shape==y.shape==(4096,2)
    errors=[]
    for (name,k),value in expected().items():
        if not args.all and (k!=0 or name not in ('10k_EMD_data','10k_EMD_noise','10k_LMD_data','10k_LMD_noise')):
            continue
        mse=np.mean((predict(parameters(name,k),x)-y)**2,dtype=np.float64)
        np.testing.assert_allclose(mse,value,atol=2e-6,rtol=2e-5,err_msg=f'{name} seed {k}')
        errors.append(abs(mse-value))
    print(f'{len(errors)} models checked, max absolute difference {max(errors):.3g}')
    report()

if __name__=='__main__':
    main()

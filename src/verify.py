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

FOLLOWUP = 'rerun-2026-12-25'
OBJECTIVES = ('EMD', 'LMD')
SAMPLERS = ('data', 'beta_left', 'uniform', 'beta_right', 'noise')
NFES = (1, 2, 4, 8)


def relocation(step):
    """Return seed-aligned errors keyed by objective, target, and training path."""
    filename = {10000: 'A_grid.csv', 50000: 'A50_grid.csv'}[step]
    records = rows(f'{FOLLOWUP}/{filename}')
    fields = ('objective', 'target', 'path', 'seed')
    entries = {tuple(r[f] for f in fields): float(r['mse_per_coordinate']) for r in records}
    expected = {(i, str(t), f'{p}{k}', str(s)) for i in OBJECTIVES
                for t in range(1, 4) for p in 'RT' for k in range(1, 4) for s in range(8)}
    assert entries.keys() == expected and len(entries) == len(records)
    assert all(int(r['step']) == step and r['nfe'] == '1' and r['n'] == '4096' for r in records)
    assert all(np.isfinite(v) and v > 0 for v in entries.values())
    return {(i, t, p): np.array([entries[i, str(t), p, str(s)] for s in range(8)])
            for i in OBJECTIVES for t in range(1, 4) for p in ('R1','R2','R3','T1','T2','T3')}


def decomposition():
    records = [r for r in rows(f'{FOLLOWUP}/C_terms.csv')
               if r['n'] == '4096' and r['intervals'] == '256']
    fields = ('M', 'B', 'U2', 'V2', 'cross', 'relative_closure')
    index = {(r['family'], int(r['seed'])): r for r in records}
    assert len(records) == len(index) == 16
    arms = {f: {k: np.array([float(index[f, s][k]) for s in range(8)]) for k in fields}
            for f in ('boundary', 'interior')}
    for arm in arms.values():
        assert np.all(arm['relative_closure'] < 1e-3)
        np.testing.assert_allclose(arm['M'], arm['U2'] + arm['V2'] + arm['cross'],
                                   atol=1e-8, rtol=1e-3)
    return {k: arms['boundary'][k] - arms['interior'][k] for k in fields}


def check_followup():
    directory = ROOT / 'results' / FOLLOWUP
    for line in (directory / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Follow-up checksum mismatch: {name}')
    for step in (10000, 50000):
        table = relocation(step)
        # Figure 3 counts each target separately before averaging over targets.
        paired = best = 0
        for objective, matched, other in [('EMD', 'R', 'T'), ('LMD', 'T', 'R')]:
            for target in range(1, 4):
                path = f'{matched}{target}'
                errors = table[objective, target, path]
                paired += np.count_nonzero(errors < table[objective, target, f'{other}{target}'])
                rivals = [v for (obj, t, p), v in table.items()
                          if obj == objective and t == target and p != path]
                best += np.count_nonzero(errors < np.min(rivals, axis=0))
        print(f'Figure 3 ({step} updates): {paired}/48 vs perpendicular, {best}/48 best of six')
        np.testing.assert_equal((paired, best), (48, 47))
        contrasts = {i: np.mean([table[i,t,f'T{t}'] - table[i,t,f'R{t}']
                               for t in range(1, 4)], axis=0) for i in OBJECTIVES}
        saved = rows(f"{FOLLOWUP}/{'A' if step == 10000 else 'A50'}_contrasts.csv")
        for i, sign in [('EMD', 1), ('LMD', -1)]:
            archived = sorted((r for r in saved if r['objective'] == i), key=lambda r: int(r['seed']))
            np.testing.assert_allclose(contrasts[i], [float(r['T-R']) for r in archived])
            print('Target relocation', step, i, 'predicted direction', sum(sign*contrasts[i] > 0), '/ 8')
    d = decomposition()
    print('LMD reallocation, 4096 inputs:', 'energy', sum(d['B'] < 0), '/ 8, map MSE', sum(d['M'] < 0), '/ 8')
    records = rows(f'{FOLLOWUP}/cifar10_5k_per_seed.csv')
    index = {(r['arm'], int(r['seed']), int(r['nfe'])): r for r in records}
    jobs = [(a, s) for a in ('E_target','E_uniform','G_target','G_uniform') for s in range(3)] + [('F1',0)]
    assert len(records) == 52 and index.keys() == {(a,s,n) for a,s in jobs for n in NFES}
    assert all(r['step']=='5000' and r['n']=='5000' for r in records)
    for i in 'EG':
        paired = rows(f'{FOLLOWUP}/{i}_pairs_5k_full.csv')
        expected_pairs = {(s,n,m) for s in range(3) for n in NFES for m in ('pixel_mse','fid_real')}
        assert len(paired)==24 and {(int(r['seed']),int(r['nfe']),r['metric']) for r in paired} == expected_pairs
        for r in paired:
            s, n, m = int(r['seed']), int(r['nfe']), r['metric']
            a,b = (float(index[f'{i}_{arm}',s,n][m]) for arm in ('target','uniform'))
            np.testing.assert_allclose([a,b,a-b], [float(r[k]) for k in ('target','uniform','diff')], rtol=0, atol=1e-12)
    print('52 follow-up CIFAR-10 records and 48 paired contrasts checked')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--all',action='store_true',help='check all 288 checkpoints instead of four')
    p.add_argument('--followup', action='store_true', help='check the follow-up result snapshot and tables')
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
    if args.followup:
        check_followup()

if __name__=='__main__':
    main()

"""Evaluate one verified historical Data and Beta-left checkpoint pair."""
import csv
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path('.cifar/cifar10_identity').resolve()))
import numpy as np
import torch
import core as c
import evaluation as ev

HISTORICAL = Path('input/MeanFlow/cifar10_identity/results/cifar10_diagnostics_10k')
RESULTS = Path('results')
SAMPLERS = {'D': 'data', 'B': 'beta_left'}


def map_step(model, z, r, t):
    begin = torch.full_like(z[:, 0, 0, 0], r)
    end = torch.full_like(begin, t)
    return z - (t-r) * model(z, begin, end)


def load_pair(teacher, seed, manifest):
    models = {}
    for name, sampler in SAMPLERS.items():
        path = Path(f'.old/cifar10-10k-EMD_{sampler}_seed{seed}-weights.pt')
        assert c.sha(path) == manifest[path.name]
        state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
        if isinstance(state.get('model'), dict):
            if 'step' in state:
                assert state['step'] == 10000
            if 'job' in state:
                assert tuple(state['job']) == ('EMD', sampler, seed)
            state = state['model']
        model = c.Student(teacher, seed)
        model.load_state_dict(state, strict=True)
        models[name] = model.eval().requires_grad_(False)
    return models


def mean_square(x):
    return x.double().square().mean().item()


@torch.no_grad()
def cross(models, grid, noise, oracle, seed):
    inc, real = ev.feature_net(), ev.real_stats()
    with (HISTORICAL/'nfe_per_seed.csv').open() as stream:
        old = {row['sampler']: row for row in csv.DictReader(stream)
               if row['identity']=='EMD' and int(row['seed'])==seed and int(row['nfe'])==2}
    output = []
    for first, second in ('DD','DB','BD','BB'):
        predictions, features, paths = [], [], []
        a, b = models[first], models[second]
        for batch in noise.split(16):
            z = batch.cuda()
            pred = map_step(b, map_step(a, z, .5, 1.), 0., .5)
            predictions.append(pred.cpu())
            features.append(ev.features(inc, pred))
        predictions = torch.cat(predictions)
        mse128 = mean_square(predictions[:128]-oracle[:128])
        fid_real = ev.frechet(real, *ev.moments(np.concatenate(features)))
        if first == second:
            expected = old[SAMPLERS[first]]
            assert math.isclose(mse128, float(expected['map_mse']), rel_tol=2e-5)
            assert abs(fid_real-float(expected['fid_real'])) < .05
        for z1, zmid, z0 in zip(*(grid[j].split(16) for j in (10,5,0))):
            z1, zmid, z0 = (x.cuda() for x in (z1,zmid,z0))
            predicted_mid = map_step(a,z1,.5,1.)
            from_teacher = map_step(b,zmid,0.,.5)
            from_student = map_step(b,predicted_mid,0.,.5)
            paths.append([mean_square(predicted_mid-zmid), mean_square(from_teacher-z0),
                          mean_square(from_student-z0), mean_square(from_student-from_teacher)])
        m1, m2t, m2s, delta = np.mean(paths, axis=0)
        output.append(dict(seed=seed, pair=first+second, map_mse_5000=mean_square(predictions-oracle),
                           fid_real=fid_real, historical_map_mse_128=mse128,
                           step1_mse=m1, step2_teacher_input_mse=m2t, step2_student_input_mse=m2s,
                           step2_error_difference=m2s-m2t, step2_prediction_difference_mse=delta))
    return output


@torch.no_grad()
def distribution(models, teacher, grid, seed):
    images = c.images()
    indices = torch.randint(len(images), (256,), generator=c.rng(19217))
    data, noise = c.normalize(images[indices]), grid[-1].cuda()
    times = np.linspace(0.,1.,11)
    assert torch.equal(grid[-1].cuda(), noise)
    output = []
    for name, model in models.items():
        curves = []
        for j, t in enumerate(times):
            interpolation = (1-t)*data + t*noise
            trajectory = grid[j].cuda()
            if j==10:
                assert torch.equal(interpolation, trajectory)
            values = []
            for states in (trajectory, interpolation):
                chunks = []
                for z in states.split(16):
                    r = torch.zeros_like(z[:,0,0,0])
                    T = torch.full_like(r, t)
                    chunks.append(mean_square(c.residual(model, teacher, z, r, T, 'EMD')))
                values.append(float(np.mean(chunks)))
            curves.append(values)
        integrated = np.trapz(np.array(curves), x=times, axis=0)
        b_e, g_sq = map(float, integrated)
        signed = math.sqrt(b_e)-math.sqrt(g_sq)
        output.append(dict(seed=seed,sampler=SAMPLERS[name],B_E=b_e,g_E_squared=g_sq,
                           signed_rms_difference=signed,tau_E=abs(signed),curves=curves))
    return output


def main():
    seed = int(sys.argv[1])
    assert seed in (0,1,2)
    assert int(os.environ['CUDA_VISIBLE_DEVICES']) in (2,3,4,5)
    manifest = {row['name']: row['digest'].split(':')[1]
                for row in c.read(Path('.old/manifest.json'))}
    c.setup()
    teacher = c.load_teacher()
    models = load_pair(teacher, seed, manifest)
    directory = c.OUT/'cifar10_diagnostics_10k'
    grid = torch.load(directory/'grid.pt', weights_only=True, map_location='cpu')
    noise = torch.load(c.BIG/'noise_5000.pt', weights_only=True, map_location='cpu')
    oracle = torch.load(directory/'teacher_5000.pt', weights_only=True, map_location='cpu')
    ref = ev.reference()
    assert grid.shape == (11,256,3,32,32)
    assert noise.shape == oracle.shape == (5000,3,32,32)
    assert torch.equal(noise[:128], ref['noise']) and torch.equal(oracle[:128], ref['oracle'])
    assert torch.equal(grid[-1,:128], noise[:128])
    for label, task in [('I4', lambda: cross(models,grid,noise,oracle,seed)),
                        ('I5', lambda: distribution(models,teacher,grid,seed))]:
        path = RESULTS/f'{label}_seed{seed}.json'
        if not path.exists():
            c.dump(path, task())
            print(path, flush=True)


if __name__ == '__main__':
    main()

"""Download one historical run, verify its tensors, or continue in an isolated directory."""
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import urllib.request
import zipfile

PROJECT = 'localrings/MLT_Project_Meanflow'
TAG = 'training-states-v1'
API = f'https://api.github.com/repos/{PROJECT}/releases'
GMM_SHA = 'c7782e8df4b5e7bbf93e57386198c2756f07180491bee9d58ca4d889d0111669'
GMM_RUNS = {'10k': 'identity_sampling_v1', '50k': 'identity_sampling_budget_50k',
            'intervention': 'boundary_coverage_v1'}
MODEL = r'(EMD|LMD)_(data|noise|uniform|beta_left|beta_right)_seed([0-7])'
ARM = r'(EMD|LMD)_(boundary|interior)_a(005|010|020|050)_seed([0-7])'


def assets():
    def request(url):
        with urllib.request.urlopen(url, timeout=45) as response:
            return json.load(response)
    release = request(f'{API}/tags/{TAG}')
    files = {}
    for page in range(1, 11):
        entries = request(f"{API}/{release['id']}/assets?per_page=100&page={page}")
        for a in entries:
            if a['state'] == 'uploaded' and (a.get('digest') or '').startswith('sha256:'):
                files[a['name']] = a['digest'][7:]
        if len(entries) < 100:
            break
    return files


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def download(cache, name, digest):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    if not path.exists():
        part = path.with_suffix('.partial')
        url = f'https://github.com/{PROJECT}/releases/download/{TAG}/{name}'
        print('Fetching', name, flush=True)
        with urllib.request.urlopen(url, timeout=180) as response, part.open('wb') as out:
            for b in iter(lambda: response.read(2**20), b''):
                out.write(b)
        if checksum(part) != digest:
            raise ValueError(f'Checksum mismatch for {name}')
        part.replace(path)
    if checksum(path) != digest:
        raise ValueError(f'Corrupt cached file {path}')
    print('SHA-256 verified', path)
    return path


def load_gmm(cache, group, name):
    import torch
    path = download(cache, 'gmm-resume.zip', GMM_SHA)
    member = f'{GMM_RUNS[group]}/{name}/last.pt'
    with zipfile.ZipFile(path) as archive:
        return torch.load(io.BytesIO(archive.read(member)), weights_only=True, map_location='cpu')


def load_cifar(cache, step, name, weights_only):
    import torch
    prefix = f'cifar10-{step//1000}k-{name}'
    keys = ['weights'] if weights_only else ['weights', 'resume']
    names = [f'{prefix}-{key}.pt' for key in keys]
    receipt = cache / (prefix + '.json')
    known = json.loads(receipt.read_text()) if receipt.exists() else {}
    if not all(n in known for n in names):
        known = assets()
    for n in names:
        if n not in known:
            raise SystemExit(f'{n} is unavailable. Run "python src/restore.py list" for ready runs.')
    files = [download(cache, n, known[n]) for n in names]
    receipt.write_text(json.dumps({n: known[n] for n in names}, indent=2))
    state = {} if weights_only else torch.load(files[1], map_location='cpu', weights_only=True, mmap=True)
    state['model'] = torch.load(files[0], map_location='cpu', weights_only=True, mmap=True)
    if not weights_only:
        assert state['step'] == step and '%s_%s_seed%d' % state['job'] == name
    return state


def validate(state, mode, weights_only=False):
    import torch
    assert len(state['model']) == (566 if mode == 'cifar10' else 9)
    for v in state['model'].values():
        assert torch.isfinite(v).all()
    if weights_only:
        return
    opt = state['optimizer']
    parameters = opt['param_groups'][0]['params']
    assert len(parameters) == len(opt['state']) > 0
    for k in parameters:
        block = opt['state'][k]
        assert int(block['step']) == state['step']
        assert block['exp_avg'].shape == block['exp_avg_sq'].shape
        assert torch.isfinite(block['exp_avg']).all() and torch.isfinite(block['exp_avg_sq']).all()
    streams = ('dr', 'tr') if mode == 'gmm' else ('rng', 'global_cpu_rng', 'global_cuda_rng')
    for key in streams:
        assert state[key].dtype == torch.uint8 and state[key].numel() > 0
    assert state['history'][-1]['step'] == state['step']
    print('Validated parameters, Adam, history and RNG at step', state['step'])


def gmm(work, args, state, output):
    import torch
    from unittest.mock import patch
    sys.path.insert(0, str(work))
    import identity_sampling as study
    import boundary_coverage as coverage
    import toy
    model = toy.MeanFlow()
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    ref = study.reference(work/'runs/pilot_v1/reference.pt', 'cpu')
    with torch.no_grad():
        mse = (toy.generate(model, ref['noise'], 1) - ref['oracle']).square().mean().item()
    assert abs(mse - state['history'][-1]['map_mse_per_coordinate']) < 2e-5
    print('Replayed coordinate MSE', mse)
    if not args.extra:
        return
    if args.extra % 1000:
        raise SystemExit('GMM continuation uses multiples of 1000 updates.')
    ident, sampler, seed = args.name.split('_', 1)[0], args.name[4:].rsplit('_seed', 1)[0], int(args.name[-1])
    context = contextlib.nullcontext()
    if args.budget == 'intervention':
        _, family, dose, _ = re.fullmatch(ARM, args.name).groups()
        def mixed(draws, unused):
            return coverage.mixed(draws, ident, family, int(dose))
        context = patch.object(study, 'times', mixed)
    torch.backends.cuda.matmul.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    toy.save_checkpoint(output/'last.pt', state)
    ref = study.reference(work/'runs/pilot_v1/reference.pt', 'cuda:0')
    with context:
        study.run(output, ident, sampler, seed, ref,
                  dict(restored_from=args.name, budget=args.budget),
                  steps=state['step'] + args.extra)


def cifar(work, args, state, output):
    import torch
    folder = work/'cifar10'
    if not (folder/'adapted/models/ncsnpp.py').exists():
        raise SystemExit('Run src/run.py fetch for this workspace before CIFAR evaluation or training.')
    sys.path.insert(0, str(folder))
    import core
    from beta5k import core as beta
    import evaluation as ev
    core.setup()
    teacher = core.load_teacher()
    student = core.Student(teacher, int(args.name[-1]))
    student.load_state_dict(state['model'], strict=True)
    ref = ev.reference()
    error = ev.map_mse(student, ref)
    print('Replayed coordinate MSE', error)
    if args.weights_only:
        return
    expected = state['history'][-1]['map_mse']
    if not math.isclose(error, expected, rel_tol=1e-3, abs_tol=1e-6):
        raise ValueError(f'Unexpected replay error. Historical MSE was {expected}')
    if not args.extra:
        return
    output.mkdir(parents=True, exist_ok=False)
    data = core.images()
    ident, sampler, seed = state['job']
    draw = beta.draw if sampler.startswith('beta_') else core.draw
    opt = torch.optim.Adam(student.parameters(), lr=1e-4)
    opt.load_state_dict(state['optimizer'])
    gen = core.rng(19000+seed)
    gen.set_state(state['rng'])
    torch.set_rng_state(state['global_cpu_rng'])
    torch.cuda.set_rng_state(state['global_cuda_rng'])
    end = state['step'] + args.extra
    # The published protocol disables dropout and uses FP32 for both objectives.
    student.eval()
    for step in range(state['step']+1, end+1):
        z, r, t = draw(data, gen, sampler, core.BATCH)
        opt.zero_grad(set_to_none=True)
        loss = 0.
        for zz, rr, tt in zip(z.split(16), r.split(16), t.split(16)):
            residual = core.residual(student, teacher, zz, rr, tt, ident)
            part = residual.float().square().mean() * (len(zz)/core.BATCH)
            part.backward()
            loss += part.detach()
        if not torch.isfinite(loss):
            raise FloatingPointError(step)
        opt.step()
        if step % 500 == 0 or step == end:
            error = ev.map_mse(student, ref)
            state['history'].append(dict(step=step, map_mse=error, loss=float(loss)))
            print('Step', step, 'coordinate MSE', error, flush=True)
            state.update(step=step, model=student.state_dict(), optimizer=opt.state_dict(),
                         rng=gen.get_state(), global_cpu_rng=torch.get_rng_state(),
                         global_cuda_rng=torch.cuda.get_rng_state())
            core.save(output/'last.pt', state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['list', 'gmm', 'cifar10'])
    p.add_argument('work', type=Path, nargs='?')
    p.add_argument('name', nargs='?')
    p.add_argument('--budget', default='10k', help='10k, 50k or intervention for GMM, 1k to 10k for CIFAR')
    p.add_argument('--weights-only', action='store_true', help='CIFAR parameters without training state')
    p.add_argument('--gpu', help='One GPU ordinal or UUID for CIFAR replay or additional updates')
    p.add_argument('--extra', type=int, default=0, help='Number of additional updates')
    p.add_argument('--from-file', type=Path, help='Continue a local last.pt generated by this script')
    args = p.parse_args()
    if args.mode == 'list':
        files = assets()
        print('GMM archive available:', files.get('gmm-resume.zip') == GMM_SHA)
        for n in sorted(files):
            if n.endswith('-weights.pt'):
                prefix = n.removesuffix('-weights.pt')
                print(prefix, 'resume' if prefix+'-resume.pt' in files else 'weights')
        return
    if not args.work or not args.name:
        p.error('provide a workspace and run name')
    if args.extra < 0 or (args.extra and not args.gpu) or (args.gpu and ',' in args.gpu):
        p.error('select one GPU for additional updates')
    if args.weights_only and (args.mode != 'cifar10' or args.extra or args.from_file):
        p.error('--weights-only is for CIFAR inference')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu or ''
    import torch
    torch.set_num_threads(1)
    work = args.work.resolve()
    if not (work/'snapshot.json').exists():
        p.error('initialize a workspace with src/run.py init first')
    cache = work/'assets/released'
    if args.mode == 'gmm':
        if args.budget not in GMM_RUNS or not re.fullmatch(ARM if args.budget=='intervention' else MODEL, args.name):
            p.error('invalid GMM budget or run name')
    elif not re.fullmatch(MODEL, args.name) or int(args.name[-1]) > 2 or not re.fullmatch(r'([1-9]|10)k',args.budget):
        p.error('invalid CIFAR budget or run name')
    if args.from_file:
        state = torch.load(args.from_file, weights_only=True, map_location='cpu')
        if state.get('origin') != (args.mode,args.budget,args.name):
            p.error('local checkpoint and requested run differ')
    elif args.mode == 'gmm':
        state = load_gmm(cache,args.budget,args.name)
        assert state['step'] == (50000 if args.budget=='50k' else 10000)
    else:
        state = load_cifar(cache,int(args.budget[:-1])*1000,args.name,args.weights_only)
    validate(state,args.mode,args.weights_only)
    if args.mode=='cifar10' and not args.gpu:
        print('Ready for GPU replay or continuation in', cache)
        return
    state['origin'] = (args.mode,args.budget,args.name)
    output = work/'continuations'/f'{args.mode}-{args.budget}-{args.name}'/str(state.get('step',0)+args.extra)
    if args.mode=='gmm':
        gmm(work,args,state,output)
        if args.extra:
            path = output/'last.pt'
            saved = torch.load(path, weights_only=True, map_location='cpu')
            saved['origin'] = state['origin']
            import toy
            toy.save_checkpoint(path,saved)
    else:
        cifar(work,args,state,output)
    if args.extra:
        print('New checkpoint', output/'last.pt')


if __name__ == '__main__':
    main()

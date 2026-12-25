import csv
import json
from pathlib import Path

results = Path('results')
for objective in ('E', 'G'):
    rows = []
    for seed in range(3):
        target, uniform = [
            Path(f'runs/img_{objective}_{arm}_{seed}')
            for arm in ('target', 'uniform')
        ]
        common = [path for path in target.glob('log*.json') if (uniform / path.name).is_file()]
        for path in common:
            assert json.loads(path.read_text())['mask'] == json.loads((uniform / path.name).read_text())['mask'], path
        for nfe in (1, 2, 4, 8):
            paths = [folder / f'full_5000_{nfe}.json' for folder in (target, uniform)]
            if not all(path.is_file() for path in paths):
                continue
            assert len(common) == 100, (objective, seed, len(common))
            a, b = [json.loads(path.read_text()) for path in paths]
            for record in (a,b):
                assert (record['step'], record['nfe'], record['n'], record['seed']) == (5000,nfe,5000,seed)
            for metric in ('pixel_mse', 'fid_real'):
                rows.append(dict(seed=seed, step=5000, nfe=nfe, n=5000, metric=metric,
                                 target=a[metric], uniform=b[metric], diff=a[metric]-b[metric]))
    if rows:
        path = results / f'{objective}_pairs_5k_full.csv'
        temp = path.with_suffix('.tmp')
        with temp.open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
        print(path, len(rows))

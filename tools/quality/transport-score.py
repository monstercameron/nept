"""Compare surface irradiance to a dense, independently seeded NePT solve."""
from pathlib import Path
import argparse
import json
import numpy as np

root = Path(__file__).resolve().parents[2] / '.research/range-quality'

def read(name):
    folder = root / name
    info = json.loads((folder / 'transport.json').read_text())
    ids = np.fromfile(folder / 'group.u32', dtype='<u4')
    assert len(ids) == info['vertices']
    return info, ids

def energy(name, frame):
    value = np.fromfile(root / name / f'{frame}.f32', dtype='<f4').reshape(-1, 4)[:, :3]
    if not np.isfinite(value).all():
        raise ValueError(f'Nonfinite irradiance in {name}/{frame}')
    return value.astype('f8')

def stats(observed, target):
    delta = observed - target
    log_error = np.log(.12 + observed) - np.log(.12 + target)
    return {
        'rmse': float(np.sqrt(np.mean(delta**2))),
        'mae': float(np.abs(delta).mean()),
        'bias': float(delta.mean()),
        'log_rmse': float(np.sqrt(np.mean(log_error**2))),
        'p99': float(np.percentile(np.abs(log_error), 99)),
    }

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('reference')
    parser.add_argument('candidates', nargs='+')
    parser.add_argument('--frames', nargs='+', type=int, default=[4, 48, 128, 600, 1200])
    args = parser.parse_args()
    ref, groups = read(args.reference)
    animated = ref['mode'] == 'dense-motion'
    if not (animated or ref['mode'] == 'dense'):
        raise ValueError('Expected a dense reference')
    truth = energy(args.reference, ref['saved'][-1])
    # Unreferenced export padding has a sentinel object index and zero lighting.
    scene = json.loads((root.parents[1] / 'public/range/scene.json').read_text())
    active = groups < len(scene['groups'])
    subsets = {'all': active, 'viewmodel': groups == 0, 'shell': groups == 1, 'props': (groups > 1) & active}
    kinds = np.asarray([g['kind'] for g in scene['groups']])
    k = kinds[np.where(active, groups, 0)]
    subsets.update({'swing': np.isin(k, [15, 16, 17]), 'paper': np.isin(k, [18, 19]),
                    'carousel': np.isin(k, [20, 21]), 'pop': np.isin(k, [14, 22])})
    print('variant  step  RGB_RMSE   MAE    bias    log_RMSE  weapon  shell  props')
    for name in args.candidates:
        info, ids = read(name)
        if info['path'] != ref['path'] or not np.array_equal(ids, groups):
            raise ValueError('Incompatible pose or mesh')
        if animated != (info['mode'].endswith('motion')):
            raise ValueError('Expected matching animation modes')
        report = {'source': info, 'reference': ref, 'errors': {}}
        for i in info['saved']:
            if animated:
                truth = energy(args.reference, i)
            values = energy(name, i)
            row = {k: stats(values[idx], truth[idx]) for k, idx in subsets.items()}
            report['errors'][i] = row
            if i in args.frames or i == info['saved'][-1]:
                numbers = [row['all'][k] for k in ('rmse', 'mae', 'bias', 'log_rmse')]
                numbers.extend(row[k]['log_rmse'] for k in ('viewmodel', 'shell', 'props'))
                print(name, i, ' '.join(f'{v:.5f}' for v in numbers))
        if animated:
            report['mean'] = {k: {metric: np.mean([r[k][metric] for r in report['errors'].values()])
                                  for metric in row[k]} for k in subsets}
            print(name, 'mean log_rmse', {k: round(v['log_rmse'], 5) for k, v in report['mean'].items()})
        (root / name / 'errors.json').write_text(json.dumps(report, indent=2))

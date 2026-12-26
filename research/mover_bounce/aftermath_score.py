"""Score aftermath.mjs. python aftermath_score.py <tag>"""
import json, sys
import numpy as np
from common import HERE

root = HERE / 'scratch' / sys.argv[1]
EARLY = (1, 2, 3, 4)
size = lambda a: float((a.astype(np.float64)**2).sum())


def read(path):
    info = json.loads(path.read_text())
    data = np.fromfile(path.with_suffix('.f32'), '<f4').reshape(len(info['arrays']), len(info['rows']), 2, 3)
    if not np.isfinite(data).all():
        raise ValueError(f'Non-finite value in {path}')
    return info, dict(zip(info['arrays'], data))


def score(info, data, use):
    """Relative RMS per arm, signal and frame, averaged over phases, with the phase range."""
    truth = {f: data.get(f'ref-{f}', data['ref-12']).mean(axis=1)[use] for f in info['reads']}
    held = truth[4 if info['moving'] else 12]
    dark = not size(held)
    scale = size(data['before'].mean(axis=1)[use]) if dark else None
    out = {}
    for arm in sorted({k.split('/')[0] for k in data if '/' in k}):
        for s, signal in enumerate(('raw', 'filtered')):
            rows = []
            for p in range(len(info['phases'])):
                wrong, right = [], []
                for f in info['reads']:
                    target = held if arm == 'resident' else truth[f]
                    wrong.append(size(data[f'{arm}/{p}/{f}'][use, s] - target))
                    right.append(scale or size(target))
                rows.append([np.sqrt(sum(wrong[:4]) / sum(right[:4]))] + [np.sqrt(w / r) for w, r in zip(wrong, right)])
            rows = np.array(rows)
            out[f'{arm}/{signal}'] = dict(pooled=rows[:, 0].mean(), low=rows[:, 0].min(), high=rows[:, 0].max(),
                                          frames=rows[:, 1:].mean(axis=0).tolist())
    ref = data['ref-4' if info['moving'] else 'ref-12'][use]
    if not dark:
        out['reference noise'] = np.sqrt(size(ref[:, 0] - ref[:, 1]) / size(held)) / 2
        if 'room' in data:
            out['room field'] = np.sqrt(size(data['room'].mean(axis=1)[use] - held) / size(held))
        if 'light' in data:
            out['share of diffuse light'] = np.sqrt(size(held) / size(data['light'].mean(axis=1)[use]))
    return out


report = {}
for path in sorted(root.glob('*.json')):
    if path.stem in ('check', 'aftermath'):
        continue
    info, data = read(path)
    tag, seen = np.array(info['tags']), np.array(info['seen'], bool)
    sets = {'visible': (tag == 0) & seen, 'all': tag == 0, 'old spot': (tag == 1) & seen,
            'new spot': (tag == 2) & seen, 'far room': (tag == 3) & seen, 'ring 1-2 m': (tag == 4) & seen}
    entry = dict(family=info['family'], seconds=info['seconds'], sets={})
    if 'near' in info:
        entry['cost'] = info['cost']
    for name, use in sets.items():
        if use.sum() >= 6:
            entry['sets'][name] = dict(n=int(use.sum()), **score(info, data, use))
    report[path.stem] = entry
    print(f"\n{path.stem}   raw pooled 1-4 [phase range]   by frame {info['reads']}   filtered pooled")
    for name, row in entry['sets'].items():
        extra = ', '.join(f'{k} {100*v:.1f}%' for k, v in row.items() if isinstance(v, float))
        print(f"  {name}, {row['n']} vertices. {extra}")
        for arm in ('live', 'refresh-4', 'refresh-24', 'near-24', 'resident'):
            if arm + '/raw' in row:
                r = row[arm + '/raw']
                print(f"    {arm:11}{100*r['pooled']:7.1f}% [{100*r['low']:.1f}-{100*r['high']:.1f}]   "
                      + ' '.join(f'{100*v:6.1f}' for v in r['frames']) + f"   {100*row[arm + '/filtered']['pooled']:7.1f}%")

print('\nDecision rules, visible receivers, events weighted equally')
rules = {}
for family in dict.fromkeys(e['family'] for e in report.values()):
    if family == 'follow-up':  # Post hoc, outside the registered rules.
        continue
    rules[family] = {}
    rows = [e['sets']['visible'] for k, e in report.items()
            if e['family'] == family and not k.startswith('total') and k != 'blackout' and 'visible' in e['sets']]
    for signal in ('raw', 'filtered'):
        arm = {a: float(np.mean([r[f'{a}/{signal}']['pooled'] for r in rows]))
               for a in ('live', 'refresh-4', 'refresh-24', 'resident') if all(f'{a}/{signal}' in r for r in rows)}
        fixes = [arm[a] for a in arm if a.startswith('refresh')]
        rules[family][signal] = dict(**arm, problem=arm['live'] >= 1.5 * arm['resident'],
                                     classical=bool(fixes) and min(fixes) <= 2/3 * arm['live'])
        print(f'{family:10}{signal:9}', {k: round(v, 3) if isinstance(v, float) else v for k, v in rules[family][signal].items()})
report['rules'] = rules
(root / 'aftermath.json').write_text(json.dumps(report, indent=2, default=float))

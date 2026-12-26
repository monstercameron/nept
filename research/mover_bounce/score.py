"""Break the gap between the settled renderer and a stored ceiling field into causes.

python score.py <parity tag> [--net <file>] [--grid <file>]
"""
import argparse, json
import numpy as np
from common import ALL_OFF, AXES, HERE, Grid, blend_axes, ceiling, compare, live_circuits, load, notes, report

GATE = .15  # Typical error with all lamps on, from the handoff.


def by_object(model, p, n, group, span=.5):
    """Six directions per object center, blended by normal. Split objects longer than `span` metres."""
    out = np.empty((len(p), 12, 3))
    evaluations = 0
    for g in np.unique(group):
        rows = np.flatnonzero(group == g)
        low, high = p[rows].min(axis=0), p[rows].max(axis=0)
        parts = np.maximum(1, np.ceil((high - low) / span)).astype(int)
        cell = np.minimum(((p[rows] - low) / np.maximum(high - low, 1e-6) * parts).astype(int), parts - 1)
        for c in np.unique(cell, axis=0):
            take = rows[(cell == c).all(axis=1)]
            center = low + (c + .5) * (high - low) / parts
            six = model(np.tile(center, (6, 1)).astype(np.float32), AXES)
            out[take] = blend_axes(np.broadcast_to(six, (len(take), *six.shape)), n[take])
            evaluations += 6
    return out, evaluations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tag'); ap.add_argument('--net'); ap.add_argument('--grid')
    args = ap.parse_args()
    root = HERE / 'scratch' / args.tag
    rows = {}

    def show(title, guess, truth):
        rows[title] = compare(guess, truth)
        print(f'{title:58} {report(rows[title])}')

    if (root / 'constant.json').exists():
        live = sum(np.fromfile(root / f'constant-live-{i}.f32', '<f4').reshape(-1, 4)[:, 0] for i in (0, 1)) / 2
        _, _, a, b = load(root / 'constant-reference.bin')
        mine = (a + b)[:, 0, 0] / 2
        rows['constant'] = dict(live=float(np.median(live)), reference=float(np.median(mine)),
                                ratio=float(np.median(live / np.maximum(mine, 1e-6))))
        print('Unit field, median reading', rows['constant'])
    if (root / 'direct.json').exists():
        ids = np.fromfile(root / 'direct-ids.i32', '<i4')
        for mask in json.loads((root / 'direct.json').read_text())['masks']:
            a, b = (np.fromfile(root / f'direct-{k}-{mask}.f32', '<f4').reshape(-1, 4) for k in ('live', 'reference'))
            for name, use in (('static', ids == 1), ('movers', (ids > 1) & (ids < 128))):
                show(f'lamp light at {name}, live vs reference, mask {mask}', a[use, :3], b[use, :3])
                show(f'practical power at {name}, mask {mask}', a[use, 3:].repeat(3, 1), b[use, 3:].repeat(3, 1))
    if (root / 'trace.json').exists():
        field, path = (np.mean(load(root / f'trace-{k}.bin')[2:], axis=0) for k in ('field', 'path'))
        show('vertex field vs true paths, all on', ceiling(field), ceiling(path))
        show('vertex field vs true paths, one on', field[:, :12], path[:, :12])
    if (root / 'blindness.json').exists():
        see = {k: np.mean(load(root / f'see-{k}.bin')[2:], axis=0) for k in ('all', 'own', 'room')}
        room = np.mean(load(root / 'room-nearest.bin')[2:], axis=0)
        show('noise: same scene, independent field and rays', ceiling(np.mean(load(root / 'full-nearest.bin')[2:], axis=0)), ceiling(see['all']))
        show('final gather ignores other props', ceiling(see['own']), ceiling(see['all']))
        show('final gather ignores every prop', ceiling(see['room']), ceiling(see['all']))
        show('and the room field never saw props', ceiling(room), ceiling(see['all']))
        own, any_prop = (notes(root / f'see-{k}.notes')[:, 3] for k in ('own', 'all'))
        rows['prop hits'] = dict(own=float(own.mean()), any=float(any_prop.mean()))
        print('Mean share of rays that hit a prop', rows['prop hits'])
    if (root / 'live.json').exists() and (root / 'reference.json').exists():
        info = json.loads((root / 'live.json').read_text())
        owner = np.fromfile(root / 'owner.i32', '<i4').reshape(-1, 3)
        live = {m: [np.fromfile(root / f'live-{m}-{i}.f32', '<f4').reshape(-1, 4)[:, :3] for i in (0, 1)]
                for m in info['masks']}

        def ref(name):
            return np.mean(load(root / (name + '.bin'))[2:], axis=0)
        fields = {k: ref(k) for k in ('full-nearest', 'full-plain', 'room-nearest', 'room-plain', 'room-nearest-cloth', 'handoff')}
        p, n, *_ = load(root / 'room-nearest.bin')
        models = {}
        if args.net:
            from learn import restore
            models['network'] = restore(HERE / 'scratch' / args.net)
        if args.grid:
            models['grid'] = Grid.read(HERE / 'scratch' / args.grid)
        for name, model in list(models.items()):
            fields[name] = model(p, n)
            fields[name + ' per object'], used = by_object(model, p, n, owner[:, 1])
            print(name, 'per object uses', used, 'evaluations for', len(p), 'vertices')
        blocked = notes(root / 'full-live-0.notes')[:, 3]
        for mask in info['masks']:
            state = {0: 'all on', ALL_OFF: 'all off'}.get(mask) or f'circuit {live_circuits(mask)[0]}'
            print('\n' + state)
            both = (live[mask][0] + live[mask][1]) / 2
            capped, uncapped = ref(f'full-capped-{mask}'), ref(f'full-live-{mask}')
            show(f'{state}: live first half vs second half', *live[mask])
            show(f'{state}: live vs reference, lamps and practicals', both, capped.sum(axis=1))
            show(f'{state}: removing both caps', uncapped.sum(axis=1), capped.sum(axis=1))
            if mask == ALL_OFF:
                show(f'{state}: ceiling channels must be zero', ceiling(fields['room-nearest'], mask), np.zeros_like(both))
                continue
            # Lamps-only truth. Subtracting the practical solve ignores cap interactions.
            truth = both - (live[ALL_OFF][0] + live[ALL_OFF][1]) / 2
            exact = ceiling(uncapped)
            show(f'{state}: practical share lost if all bounce is replaced', truth, both)
            show(f'{state}: fixed nearest role vs switch-dependent role', ceiling(fields['full-nearest'], mask), exact)
            show(f'{state}: stripPower everywhere vs switch-dependent role', ceiling(fields['full-plain'], mask), exact)
            show(f'{state}: room without props vs with props', ceiling(fields['room-nearest'], mask), ceiling(fields['full-nearest'], mask))
            show(f'{state}: rest-pose fabric in the room', ceiling(fields['room-nearest-cloth'], mask), ceiling(fields['room-nearest'], mask))
            for name in fields:
                if name.startswith('full'):
                    continue
                guess = ceiling(fields[name], mask)
                show(f'{state}: {name} vs live ceiling', guess, truth)
                show(f'{state}: {name} vs noise-free capped ceiling', guess, ceiling(capped))
                clear = blocked < .05
                if clear.any():
                    show(f'{state}: {name}, under 5% prop hits', guess[clear], truth[clear])
        kinds = {int(k): compare(ceiling(fields['room-nearest'])[owner[:, 2] == k],
                                 (live[0][0] + live[0][1] - live[ALL_OFF][0] - live[ALL_OFF][1])[owner[:, 2] == k] / 2)
                 for k in np.unique(owner[:, 2])}
        rows['room-nearest by kind, all on'] = kinds
        for k, row in kinds.items():
            print(f'kind {k:2d}  {report(row)}')
        for name in ('room-nearest', 'network', 'grid'):
            row = rows.get(f'all on: {name} vs live ceiling')
            if row:
                print(f"\n{name}: typical error {100*row['median']:.1f}%, gate {'passes' if row['median'] <= GATE else 'fails'} at 15%")
    (root / 'score.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()

"""Screen-space pilot test. One keep/skip decision per tile and ray type."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn


def unpack(xy):
    z = 1 - np.abs(xy).sum(-1, keepdims=True)
    folded = (1 - np.abs(xy[..., ::-1])) * np.where(xy < 0, -1., 1.)
    n = np.concatenate((np.where(z < 0, folded, xy), z), axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def tiles(data, side):
    h, w, c = data.shape
    return data[:h//side*side, :w//side*side].reshape(
        h//side, side, w//side, side, c).transpose(0, 2, 1, 3, 4).reshape(-1, side*side, c)


def features(a, side, specular, phase):
    # Geometry is known for both halves. Ray results are available only for
    # the pilot. Only fully occupied tiles may drop their second half.
    n = unpack(a[..., 4:6])
    code = np.maximum(a[..., 15], 0).astype(np.int32)
    share = (code >> 6) / 31
    rough = (code & 63) / 63
    response = a[..., 11]
    gloss = np.where(response < 0, -1-response, response)
    if specular:
        active = (a[..., 3] > 0) & (gloss > 0)
        # Compress HDR outliers consistently in the two estimators.
        y = np.log1p(np.maximum(0, a[..., 16:19]))
    else:
        active = (a[..., 3] > 1) & (a[..., 1] < 2) & (n[..., 1] > .18) & (share > 0)
        y = (a[..., 19:20] - 1).clip(0, 1)
    valid = active.all(1)
    pilot = ((np.indices((side, side)).sum(0).ravel() + phase) % 2) == 0
    known = y[valid][:, pilot]
    truth = y[valid][:, ~pilot]
    # Position, normal and material inputs can be used before tracing.
    g = a[valid]
    mean = known.mean(1, keepdims=True)
    spread = known.std(1).mean(1)
    normal = n[valid]
    tilt = 1 - (normal * normal[:, :1]).sum(-1).min(1)
    offset = g[..., :3] - g[:, :1, :3]
    thickness = np.abs((offset * normal[:, :1]).sum(-1)).max(1)
    boundary = np.ptp(g[..., 3], axis=1) != 0
    r = rough[valid]
    sh = share[valid]
    values = np.column_stack([
        mean.mean((1, 2)), spread, np.ptp(known, axis=1).mean(1),
        tilt, thickness, boundary, r.mean(1), np.ptp(r, axis=1),
        sh.mean(1), np.ptp(sh, axis=1), np.ptp(gloss[valid], axis=1),
        np.linalg.norm(g[..., 6:8], axis=-1).mean(1),
        np.ptp(g[..., 8:11], axis=1).mean(1),
        np.ptp(g[..., 12:15], axis=1).mean(1),
    ]).astype('f')
    # All arms predict exactly the same mean. Only their tile ranking differs.
    error = ((truth-mean)**2).mean((1, 2))
    bad = (np.abs(truth-mean).max((1, 2)) > .1)
    compatible = ~boundary & (tilt < .06) & (thickness < .035)
    return values, error, bad, compatible, int(active.sum())


def fit(x, y):
    torch.manual_seed(23)
    torch.set_num_threads(1)
    x, y = torch.tensor(x), torch.tensor(y, dtype=torch.float32)
    mu, sd = x.mean(0), x.std(0).clamp_min(.0001)
    def normalize(v):
        return ((v-mu)/sd).clamp(-6, 6)
    x = normalize(x)
    net = nn.Sequential(nn.Linear(x.size(1), 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.Adam(net.parameters(), lr=.005)
    target = torch.log1p(10000*y)
    for _ in range(600):
        i = torch.randint(len(y), (512,))
        loss = (net(x[i])[:, 0]-target[i]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    def predict(v):
        with torch.no_grad():
            return net(normalize(torch.tensor(v)))[:, 0].numpy()
    return predict


def assess(rows, fraction, side):
    # Equal count in every frame. Hash breaks ties without looking at truth.
    rng = np.random.default_rng(709)
    selected = {}
    total = eligible = count = 0
    for x, err, bad, compatible, rays, pred in rows:
        total += rays
        eligible += len(err)
        k = int(fraction*len(err))
        count += k
        tie = rng.random(len(err))
        scores = dict(random=tie, variance=x[:, 1], surface=x[:, 1]+100*(~compatible),
                      learned=pred, oracle=err)
        for method, score in scores.items():
            take = np.lexsort((tie, score))[:k]
            row = selected.setdefault(method, [0., 0])
            row[0] += float(err[take].sum())
            row[1] += int(bad[take].sum())
    assert count > 0
    return dict(active=total, eligibleTiles=eligible, selectedTiles=count,
                skippedPct=100*count*side*side/2/total,
                scores={m: dict(rms=(v[0]/count)**.5, badTilePct=100*v[1]/count)
                        for m, v in selected.items()})


def main(folder):
    cfg = json.loads((folder/'plan.json').read_text())
    assert set(cfg['train']).isdisjoint(cfg['test'])
    report = dict(capture=cfg, results=[])
    for side in [4, 2]:
        for spec in [False, True]:
            def load(paths):
                for path in paths:
                    for phase, f in enumerate(cfg['frames']):
                        a = np.fromfile(folder/f'{path}-{f}.bin', '<f2').reshape(
                            cfg['height']//2, cfg['width']//2, 20).astype('f')
                        assert np.isfinite(a).all()
                        yield features(tiles(a, side), side, spec, phase)
            train = list(load(cfg['train']))
            x, y = [np.concatenate(col) for col in list(zip(*train))[:2]]
            predict = fit(x, y)
            rows = [(*row, predict(row[0])) for row in load(cfg['test'])]
            for fraction in [.25, .5, .75]:
                entry = dict(tile=side*2, ray='gloss' if spec else 'shadow',
                             fraction=fraction, **assess(rows, fraction, side))
                report['results'].append(entry)
                if fraction == .5:
                    print(entry, flush=True)
    (folder/'clusters.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))

"""Measure long steady views against a single high-density stationary solution."""
from pathlib import Path
import argparse
import json
import numpy as np
from score import read, data, luma, check_scene

def metrics(candidates, truth):
    target = truth[0].astype('f')
    rgb = candidates.astype('f')
    residual = rgb - target
    error = luma(residual)
    edge = np.abs(np.diff(luma(target), axis=1)) > 18
    def rms(x):
        return np.sqrt(np.mean(x*x, dtype=np.float64))
    def details(x):
        return np.abs(np.diff(luma(x), axis=-1)).mean(dtype=np.float64)
    def frame(i):
        return dict(rgb=rms(residual[i]), luma=rms(error[i]), bias=error[i].mean(dtype=np.float64),
                    bottom=rms(error[i, 2*target.shape[0]//3:]),
                    detail=details(rgb[i])/details(target),
                    edge=rms(np.diff(error[i], axis=1)[edge]),
                    outliers=float(100*np.mean(np.abs(error[i])>20)))
    return {'samples': [frame(i) for i in range(len(rgb))],
            'late': dict(rgb=rms(residual[-4:]), bias=rms(residual[-4:].mean(axis=0)),
                         drift=rms(error[-4:].std(axis=0)),
                         floor_drift=rms(error[-4:, 2*target.shape[0]//3:].std(axis=0)),
                         detail=details(rgb[-4:])/details(target),
                         edge=rms(np.diff(error[-4:], axis=-1)[:, edge]))}

if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('tag')
    cli.add_argument('truth', default='settled-truth', nargs='?')
    opt = cli.parse_args()
    check_scene(opt.tag, opt.truth)
    folder = data / opt.tag
    config = json.loads((folder/'capture.json').read_text())
    output = {'config': config, 'truth': opt.truth, 'views': {}}
    late = []
    for src in sorted(folder.glob('*.rgb')):
        samples, target = read(opt.tag, src.stem), read(opt.truth, src.stem)
        if len(samples) != 16 or len(target) != 1 or target.shape[1:] != samples.shape[1:]:
            raise ValueError('Check stationary sample layout')
        result = metrics(samples, target)
        output['views'][src.stem] = result
        late.append(result['late'])
    output['late'] = {key: np.mean([row[key] for row in late]) for key in late[0]}
    print(opt.tag, 'frames 600, 660, 720, 780', {k: float(f'{v:.5f}') for k,v in output['late'].items()})
    (folder/'settled.json').write_text(json.dumps(output, indent=2))

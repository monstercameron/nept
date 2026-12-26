"""Train and replay signed subpixel variants. Use the same frames for each."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from study import data, root, run

experiments = {
    'diagBase': ['--detail', '.9'],
    'diagFine': ['--detail', '2.0'],
    'diagFlow': ['--detail', '1.4', '--temporal', '.95'],
    'diagSmall': ['--detail', '1.25', '--hidden', '12', '8'],
    'diagWide': ['--detail', '1.25', '--hidden', '32', '16'],
    'diagReplica': ['--detail', '.9', '--seed', '3131'],
}

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--renderer', default='src/range/renderer.js')
    cli.add_argument('--only', nargs='+', choices=list(experiments))
    cli.add_argument('--steps', type=int, default=16000)
    cli.add_argument('--reflection', default='src/range/reflection.json')
    cli.add_argument('--dataset', default='edges')
    options = cli.parse_args()
    reports = root / 'results/quality/directional-study'
    reports.mkdir(parents=True, exist_ok=True)
    for name in options.only or experiments:
        report = reports / (name+'.json')
        source = data/'nets'/name
        model = source/f'{options.steps}.json'
        if report.exists():
            if json.loads((reports/(name+'-config.json')).read_text())['steps'] != options.steps:
                raise ValueError('A result with different step count already exists')
            continue
        log = data / (name+'-study.log')
        if not model.exists():
            print('Training', name, flush=True)
            run([sys.executable, 'tools/quality/train.py', name, '--steps', str(options.steps),
                 '--unroll', '12', '--batch', '12', '--side', '40', '--directional',
                 '--bilinear', '--dataset', options.dataset, *experiments[name]], log)
        env = {**os.environ, 'RESOLVE_NET': str(model), 'REFLECTION_NET': options.reflection,
               'SKIP_EXISTING': '0'}
        tag = 'signed-dev'
        run(['node', 'tools/quality/capture.mjs', tag, 'dev', '768', '36', '1', '0', options.renderer], log, env)
        run([sys.executable, 'tools/quality/score.py', tag, options.dataset+'-dev-ref'], log)
        metrics = json.loads((data/tag/'metrics.json').read_text())
        for file in ('config.json', 'curve.json'):
            shutil.copy(source/file, reports/(name+'-'+file))
        report.write_text(json.dumps(metrics, indent=2))
        print(name, {k: round(v,5) for k,v in metrics['mean'].items()}, flush=True)

if __name__ == '__main__':
    main()

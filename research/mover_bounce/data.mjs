// Bake teaching, test and probe-grid records from the renderer's transport.
// node data.mjs <tag> <set[,set]> [basis] [gain]
import { mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { openLab, here, gains, modes, box, channels } from './gpu.mjs';
import * as P from './points.mjs';

// The handoff's split. Seeds 41 and 42 are never used for fitting or tuning.
export const sets = {
  s1: ['surface', 24000, 1024, 31], s2: ['surface', 24000, 1024, 32],
  a1: ['air', 24000, 1024, 33], a2: ['air', 24000, 1024, 34],
  st: ['surface', 2000, 8192, 41], at: ['air', 2000, 8192, 42],
  grid: ['grid', 0, 1024, 51],
};
if (process.argv[1]?.endsWith('data.mjs')) {
  const [tag, list = Object.keys(sets).join(','), basis = 'nearest', scale = 'live'] = process.argv.slice(2);
  if (!/^[a-z0-9_-]+$/i.test(tag ?? '') || !(basis in modes) || basis === 'live' || !(scale in gains))
    throw Error('Usage: node data.mjs <tag> [sets] [nearest|plain] [live|handoff]');
  const names = list.split(',');
  if (names.some((n) => !sets[n])) throw Error('Unknown set in ' + list);
  const dir = here + 'scratch/' + tag + '/';
  mkdirSync(dir, { recursive: true });
  if (names.some((n) => existsSync(dir + n + '.json'))) throw Error('Choose an unused tag or set');
  const revision = execFileSync('git', ['-C', here, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
  const lab = await openLab();
  for (const name of names) {
    const start = performance.now();
    const [kind, count, paths, seed] = sets[name];
    // A fresh field per set keeps test noise independent of teaching noise.
    const solve = await lab.solve({ mode: basis, gain: gains[scale], seed });
    let points,
      tried = 0;
    if (kind === 'grid') points = P.probes();
    else if (kind === 'surface') points = P.surface(lab, count, seed);
    else {
      points = new Float32Array(count * 8);
      let have = 0;
      for (let round = 0; have < count; round++) {
        if (round === 12) throw Error('Too few open-air points');
        const trial = P.air(count, seed * 1000 + round);
        const { notes } = await lab.query(trial, { paths: 128, seed: seed + 500 + round });
        for (let i = 0; i < count && have < count; i++) {
          tried++;
          if (P.open(notes, i)) points.set(trial.subarray(i * 8, i * 8 + 8), 8 * have++);
        }
      }
    }
    const { records, notes, paths: used } = await lab.query(points, { paths, seed });
    writeFileSync(dir + name + '.bin', records);
    writeFileSync(dir + name + '.notes', notes);
    const info = {
      name, kind, count: points.length / 8, paths: used, seed, tried, basis, gain: gains[scale], channels, box,
      grid: kind === 'grid' ? P.gridSize : undefined, scene: 'group 1 without fabric', solve, revision,
      adapter: lab.adapter, seconds: (performance.now() - start) / 1000,
    };
    writeFileSync(dir + name + '.json', JSON.stringify(info, null, 2));
    console.log(name, info.count, 'points', info.seconds.toFixed(1) + ' s');
  }
  process.exit(0);
}

// Compare the settled production solver with the offline reference at the
// same mover vertices, then remove one matching assumption at a time.
// node parity.mjs <tag> [part,part] [clock]
import { mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { openLab, here, gains, allOff, flags } from './gpu.mjs';

const parts = ['live', 'reference', 'direct', 'constant', 'trace', 'blindness'];
const [tag, choice = parts.join(','), clock = '2'] = process.argv.slice(2);
const chosen = choice.split(',');
if (!/^[a-z0-9_-]+$/i.test(tag ?? '') || chosen.some((p) => !parts.includes(p)) || !Number.isFinite(+clock))
  throw Error('Usage: node parity.mjs <tag> [' + parts + '] [clock]');
const dir = here + 'scratch/' + tag + '/';
mkdirSync(dir, { recursive: true });
// All on, three separate circuits near props, and practical lamps alone.
const singles = [2, 5, 6];
const masks = [0, ...singles.map((k) => allOff ^ (1 << k)), allOff];
const revision = execFileSync('git', ['-C', here, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
const save = (name, data) => writeFileSync(dir + name, data);

for (const part of chosen) {
  if (existsSync(dir + part + '.json')) throw Error('Choose an unused tag for ' + part);
  const start = performance.now();
  // The probe is compiled into the renderer, so each kind needs its own.
  const lab = await openLab({
    probe: part === 'direct' || part === 'constant' ? part : 'indirect',
    clock: +clock,
  });
  const { points, owner } = lab.receivers();
  const count = points.length / 8;
  const info = { part, clock: +clock, count, singles, masks, gains, revision, adapter: lab.adapter };
  // Pick receiver rows out of a whole-mesh vec4 array.
  const pick = (all) => {
    const out = new Float32Array(count * 4);
    for (let i = 0; i < count; i++) out.set(all.subarray(owner[i * 3] * 4, owner[i * 3] * 4 + 4), i * 4);
    return out;
  };
  async function answer(name, options, query = {}) {
    const solve = await lab.solve(options);
    const { records, notes, paths } = await lab.query(points, { paths: 1024, seed: 71, ...query });
    save(name + '.bin', records);
    save(name + '.notes', notes);
    (info.references ??= {})[name] = { solve, paths };
  }
  save('owner.i32', owner);
  if (part === 'live') {
    for (const mask of masks) (await lab.live(mask)).forEach((h, i) => save(`live-${mask}-${i}.f32`, pick(h)));
    info.frames = { burn: 240, keep: 960 };
  }
  if (part === 'reference') {
    for (const mask of masks) {
      await answer('full-capped-' + mask, { movers: true, cloth: true, mode: 'live', mask, flags: 3 });
      await answer('full-live-' + mask, { movers: true, cloth: true, mode: 'live', mask });
    }
    for (const mode of ['nearest', 'plain']) {
      await answer('full-' + mode, { movers: true, cloth: true, mode });
      await answer('room-' + mode, { mode });
    }
    await answer('room-nearest-cloth', { mode: 'nearest', cloth: true });
    await answer('handoff', { mode: 'plain', gain: gains.handoff });
  }
  if (part === 'direct') {
    // Lamp energy that secondary rays read, over every static vertex.
    for (const mask of masks) {
      const [a, b] = await lab.live(mask);
      save(`direct-live-${mask}.f32`, a.map((v, i) => (v + b[i]) / 2));
      await lab.solve({ movers: true, cloth: true, mode: 'live', mask, flags: 3, burn: 0, keep: 1, taps: 64 });
      const d = await lab.direct();
      const sum = new Float32Array(lab.vertices * 4);
      for (let i = 0; i < lab.vertices; i++) {
        for (let c = 0; c < 12; c++) for (let k = 0; k < 3; k++) sum[i * 4 + k] += d[(i * 13 + c) * 4 + k];
        sum[i * 4 + 3] = d[(i * 13 + 12) * 4]; // Red tint is one, so red is the practical power.
      }
      save(`direct-reference-${mask}.f32`, sum);
    }
    const ids = new Int32Array(lab.vertices);
    for (let i = 0; i < ids.length; i++) ids[i] = lab.attributes[i * 12 + 3];
    save('direct-ids.i32', ids);
  }
  if (part === 'constant') {
    // Every valid link carries one. An enclosed receiver must read the
    // per-ray gain itself: 0.924832 here, or 0.462416 if pairs were averaged.
    (await lab.live(0)).forEach((h, i) => save(`constant-live-${i}.f32`, pick(h)));
    await answer('constant-reference', { movers: true, cloth: true, mode: 'nearest', flags: 4, burn: 0, keep: 1 });
  }
  if (part === 'trace') {
    // Every 9th mover vertex, comparing vertex interpolation with real paths.
    const rows = Math.floor(count / 9),
      sparse = new Float32Array(rows * 8);
    for (let i = 0; i < rows; i++) sparse.set(points.subarray(i * 72, i * 72 + 8), i * 8);
    info.references = {};
    const solve = await lab.solve({ mode: 'nearest' });
    for (const [name, trace] of [['trace-field', false], ['trace-path', true]]) {
      const { records, notes, paths } = await lab.query(sparse, { paths: 1024, seed: 72 + trace, trace });
      save(name + '.bin', records);
      save(name + '.notes', notes);
      info.references[name] = { solve, paths };
    }
  }
  if (part === 'blindness') {
    // Keep the field of the full scene. Change only what the final gather sees.
    const scene = { movers: true, cloth: true, mode: 'nearest' };
    const { ignoreOthers, ignoreOwn } = flags;
    await answer('see-all', scene, { flags: 0, seed: 81 });
    await answer('see-own', scene, { flags: ignoreOthers, seed: 82 });
    await answer('see-room', scene, { flags: ignoreOthers | ignoreOwn, seed: 83 });
  }
  await lab.dispose();
  info.seconds = (performance.now() - start) / 1000;
  save(part + '.json', JSON.stringify(info, null, 2));
  console.log(part, count, 'mover vertices', info.seconds.toFixed(1) + ' s');
}
process.exit(0);

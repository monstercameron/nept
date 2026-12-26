// Capture raw indirect light for the lights-out mixer study.
//   node tools/quality/mixer-capture.mjs TAG parity|fit|refa|refb|live TRANSPORT.wgsl [rest|blocker]
// Each split is a separate run of about a minute. Run them one at a time.
// The replacement transport shader is injected at run time.
import { openRange, assets } from '../range-native.mjs';
import { InteractiveRange } from '../../src/range/gameplay.js';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { freemem } from 'node:os';
import { freeze } from './transfer.mjs';
import { denseTransport } from './dense-transport.mjs';
import { vertexAreas } from './vertex-areas.mjs';
import { fingerprint } from './transport-settings.mjs';
import { orders, progression, fitMasks, heldOut, encodeDim, dimmable, place, blocker } from './mixer.mjs';

const [tag, mode, shaderPath, part] = process.argv.slice(2);
if (
  !/^[a-z0-9_-]+$/i.test(tag ?? '') ||
  !['parity', 'fit', 'refa', 'refb', 'live'].includes(mode) ||
  !shaderPath
)
  throw Error('Expected TAG parity|fit|refa|refb|live TRANSPORT.wgsl');
if (part && !['rest', 'blocker'].includes(part)) throw Error('Unknown part');
if (freemem() < 4 * 2 ** 30) throw Error('Under 4 GB of memory is free. Not starting.');
if (assets.nedo) throw Error('Only frozen geometry is supported');
const root = '.research/range-quality/' + tag;
mkdirSync(root, { recursive: true });
const own = readFileSync(new URL('../../src/range/transport.wgsl', import.meta.url), 'utf8');
const trial = readFileSync(shaderPath, 'utf8');
const swap = (code) => {
  if (!code.includes(own)) throw Error('Missing original transport kernel');
  return dimmable(code.replace(own, () => trial));
};
// The dense reference predates the source and sample-count arguments.
function reference(code, salt, frozen) {
  const old = 'illuminate(origin,n,seed+31u,receiver,0.,&sampled)';
  const dense = denseTransport(code, salt, 'camera', 'live', frozen);
  if (dense.split(old).length !== 2) throw Error('Unexpected reference layout');
  return dense.replace(old, 'illuminate(origin,n,stripCenter(origin),seed+31u,receiver,0.,false,&sampled)');
}
const game = new InteractiveRange(assets);
const poseHash = freeze(game, 128, 72);
const rest = game.transforms.slice();
const seeds = { fit: 593621, refa: 913109, refb: 177117 };

async function open(transform) {
  let solved;
  const info = {};
  const { renderer } = await openRange(128, 72, {
    articulated: true,
    transportOnly: true,
    dense: mode !== 'live',
    transformShader: (code) => transform(swap(code)),
    observeIndirect: (b) => (solved = b),
    observe(_, mesh, count) {
      info.vertices = count;
      info.meshHash = fingerprint(mesh);
      const v = new Float32Array(mesh, 0, count * 12);
      const ids = new Uint32Array(count),
        points = new Float32Array(count * 3);
      for (let i = 0; i < count; i++) {
        const id = (ids[i] = v[i * 12 + 3]);
        const m = rest.subarray(id * 20, id * 20 + 16);
        for (let k = 0; k < 3; k++)
          points[i * 3 + k] =
            m[k] * v[i * 12] + m[4 + k] * v[i * 12 + 1] + m[8 + k] * v[i * 12 + 2] + m[12 + k];
      }
      writeFileSync(root + '/areas.f32', new Uint8Array(vertexAreas(mesh, count).buffer));
      writeFileSync(root + '/groups.u32', new Uint8Array(ids.buffer));
      writeFileSync(root + '/points.f32', new Uint8Array(points.buffer));
    },
  });
  const { device } = renderer;
  const read = device.createBuffer({
    size: solved.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  return {
    renderer,
    device,
    info,
    async save(path) {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(solved, 0, read, 0, solved.size);
      device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const values = new Float32Array(read.getMappedRange());
      if (!values.every(Number.isFinite)) throw Error('Nonfinite field at ' + path);
      writeFileSync(path, new Uint8Array(values.buffer));
      read.unmap();
    },
  };
}
const setPose = (pose) => {
  game.transforms.set(rest);
  place(game.transforms, pose);
};
const record = {
  mode,
  poseHash,
  shader: fingerprint(Buffer.from(trial)),
  orders,
  blocker,
  groups: game.groups.length,
  seconds: {},
};

if (mode === 'parity') {
  // Cached fixture terms against a full evaluation, same seed. The second
  // state has a partly dimmed circuit.
  const states = [0x025, encodeDim(progression(orders.scatter)[6], orders.scatter[6], 0.5)];
  for (const frozen of [true, false]) {
    const t = await open((code) => reference(code, seeds.fit, frozen));
    Object.assign(record, t.info);
    for (const [j, lane] of states.entries()) {
      t.renderer.restart();
      game.frame[75] = lane;
      for (let i = 1; i <= 96; i++) {
        t.renderer.draw(game.frame, game.transforms);
        if (i % 8 === 0) await t.device.queue.onSubmittedWorkDone();
      }
      await t.save(root + '/parity-' + j + '-' + frozen + '.f32');
    }
    t.device.destroy();
  }
  const load = (j, f) => new Float32Array(readFileSync(root + '/parity-' + j + '-' + f + '.f32').buffer);
  record.max_difference = states.map((_, j) => {
    const a = load(j, true),
      b = load(j, false);
    return a.reduce((m, x, i) => Math.max(m, Math.abs(x - b[i])), 0);
  });
  console.log('largest difference', record.max_difference);
} else if (mode !== 'live') {
  const scatter = progression(orders.scatter);
  const dims = [2, 6, 9].flatMap((k) =>
    [0.75, 0.5, 0.25].map((level) => ({ mask: scatter[k], circuit: orders.scatter[k], level })),
  );
  record.dims = dims;
  record.heldOut = heldOut;
  const on = (masks) => masks.map((m) => ({ name: String(m), lane: m }));
  const dimmed = dims.map((d) => ({
    name: d.mask + '-' + d.circuit + '-' + d.level * 100,
    lane: encodeDim(d.mask, d.circuit, d.level),
  }));
  const jobs = [
    ['fit', 'rest', 96, on([...new Set([...fitMasks(), ...heldOut])])],
    ['fit', 'moved', 96, on(scatter)],
    ['fit', 'gone', 96, on(scatter)],
  ];
  for (const s of ['refa', 'refb'])
    jobs.push(
      [
        s,
        'rest',
        192,
        [...on([...new Set([0, 4095, ...Object.values(orders).flatMap(progression)])]), ...dimmed],
      ],
      [s, 'moved', 192, on(scatter)],
      [s, 'gone', 192, on(scatter)],
    );
  record.fitMasks = fitMasks();
  record.jobs = jobs.map(([split, pose, visits, states]) => ({ split, pose, visits, states: states.length }));
  for (const split of [mode]) {
    const t = await open((code) => reference(code, seeds[split], true));
    Object.assign(record, t.info);
    for (const [s, pose, visits, states] of jobs) {
      if (s !== split || (part && (pose === 'rest') !== (part === 'rest'))) continue;
      const dir = root + '/' + split + '-' + pose;
      mkdirSync(dir, { recursive: true });
      setPose(pose);
      const start = performance.now();
      for (const { name, lane } of states) {
        t.renderer.restart();
        game.frame[75] = lane;
        let previous;
        for (let i = 1; i <= visits; i++) {
          t.renderer.draw(game.frame, game.transforms);
          if (i % 8 === 0) {
            // Keep one batch queued behind the running one.
            await previous;
            previous = t.device.queue.onSubmittedWorkDone();
          }
        }
        await t.save(dir + '/' + name + '.f32');
      }
      const seconds = (performance.now() - start) / 1000;
      record.seconds[split + '-' + pose] = seconds;
      console.log(split, pose, states.length, 'states', visits, 'visits', seconds.toFixed(1) + 's');
    }
    t.device.destroy();
  }
} else {
  // The deployed sparse solver runs through the round, 48 frames per event.
  // In the second pass the blocker moves midway and is later removed.
  const t = await open((code) => code);
  Object.assign(record, t.info);
  const frames = 48,
    keep = [1, 4, 24, 48];
  record.live = { frames, keep, warm: 192 };
  for (const scenario of ['rest', 'moving']) {
    const dir = root + '/live-' + scenario;
    mkdirSync(dir, { recursive: true });
    t.renderer.restart();
    let clock = 0;
    for (const [k, mask] of progression(orders.scatter).entries()) {
      // Matches the poses used by the scorer: moved at event 4, gone at 8.
      setPose(scenario === 'rest' || k < 4 ? 'rest' : k < 8 ? 'moved' : 'gone');
      game.frame[75] = mask;
      const count = k ? frames : 192;
      for (let i = 1; i <= count; i++) {
        t.renderer.draw(game.frame, game.transforms);
        if (keep.includes(k ? i : i - count + frames))
          await t.save(dir + '/' + k + '-' + (k ? i : i - count + frames) + '.f32');
        else if (++clock % 8 === 0) await t.device.queue.onSubmittedWorkDone();
      }
    }
    console.log('live', scenario);
  }
  t.device.destroy();
}
writeFileSync(
  root + '/' + mode + (part === 'blocker' ? '-blocker' : '') + '.json',
  JSON.stringify(record, null, 2),
);
process.exit(0);

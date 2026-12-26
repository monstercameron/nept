// Run with Node + native Dawn. Each batch resolves timestamps once, outside the timed frames.
import { mkdirSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { openRange, Shoothouse, assets } from './range-native.mjs';
const [label = 'current', size = '1280', frames = '36'] = process.argv.slice(2);
const width = Number(size),
  height = Math.round((width * 9) / 16),
  count = Number(frames);
const dir = '.research/range-profile/' + label;
mkdirSync(dir, { recursive: true });
function profile(device, keys) {
  const n = keys.length * 2,
    active = [];
  const stride = Math.ceil(n / 32) * 256;
  const querySet = device.createQuerySet({ type: 'timestamp', count: n });
  const data = device.createBuffer({
    size: stride * count,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  });
  const read = device.createBuffer({
    size: data.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const writes = Object.fromEntries(
    keys.map((k, i) => [k, { querySet, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 }]),
  );
  let i = -1;
  return {
    writes(key) {
      if (i >= 0) {
        (active[i] ??= []).push(key);
        return writes[key];
      }
    },
    start() {
      active.length = 0;
      i = 0;
    },
    resolve(enc) {
      if (i >= 0) enc.resolveQuerySet(querySet, 0, n, data, stride * i++);
    },
    async collect() {
      i = -1;
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(data, 0, read, 0, data.size);
      device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const times = new BigUint64Array(read.getMappedRange()),
        rows = [];
      for (let j = 0; j < count; j++) {
        const b = (j * stride) / 8;
        const start = writes[active[j][0]].beginningOfPassWriteIndex;
        const end = writes[active[j].at(-1)].endOfPassWriteIndex;
        const row = { total: Number(times[b + end] - times[b + start]) / 1e6 };
        keys.forEach(
          (k, x) =>
            (row[k] = active[j].includes(k) ? Number(times[b + 2 * x + 1] - times[b + 2 * x]) / 1e6 : 0),
        );
        rows.push(row);
      }
      read.unmap();
      return rows;
    },
  };
}
async function setup(tag, factory) {
  let timer;
  const { renderer, output } = await openRange(
    width,
    height,
    { profile: (...args) => (timer = profile(...args)) },
    factory,
  );
  return { renderer, output, timer, tag, game: new Shoothouse(assets), paths: {} };
}
const variants = [await setup('current')];
if (process.argv[5]) {
  const { createRangeRenderer } = await import(pathToFileURL(process.argv[5]));
  variants.push(await setup('baseline', createRangeRenderer));
}
const pitch = Math.ceil(width / 64) * 256;
async function save({ renderer: { device }, output, tag }, name) {
  const pixels = device.createBuffer({
    size: pitch * height,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: output }, { buffer: pixels, bytesPerRow: pitch }, [width, height]);
  device.queue.submit([enc.finish()]);
  await pixels.mapAsync(GPUMapMode.READ);
  writeFileSync(dir + '/' + tag + '-' + name + '.raw', new Uint8Array(pixels.getMappedRange()));
  pixels.unmap();
}
async function run(v, pose, rep) {
  const { renderer, game, timer, paths, tag } = v;
  const { device } = renderer;
  const [name, x, z, yaw, tilt] = pose;
  game.reset();
  game.frame.set([width, height], 68);
  let start;
  for (let i = -16; i < count; i++) {
    const t = (i + 16) / 60;
    game.eye.set(x + (name === 'walk' ? t : 0), 0.278, z);
    game.yaw = yaw - (name === 'walk' ? t * 0.28 : 0);
    game.pitch = tilt;
    if (name === 'bench' && i === count - 6) {
      game.groups[11].broken = true;
      game.groups[11].hit = game.clock;
    }
    game.update(1 / 60, width / height);
    if (i === 0) {
      await device.queue.onSubmittedWorkDone();
      timer.start();
      start = performance.now();
    }
    renderer.draw(game.frame, game.transforms);
    if (i % 6 === 5) await device.queue.onSubmittedWorkDone();
  }
  await device.queue.onSubmittedWorkDone();
  const elapsed = performance.now() - start;
  const rows = await timer.collect();
  (paths[name] ??= []).push({ elapsed, rows });
  console.log(
    tag,
    name,
    rep,
    'median GPU ms',
    rows
      .map((r) => r.total)
      .sort((a, b) => a - b)
      [count >> 1].toFixed(3),
    'batch ms/frame',
    (elapsed / count).toFixed(3),
  );
  if (!rep) {
    await save(v, name);
    if (name === 'walk') {
      game.shoot();
      game.update(0.025, width / height);
      renderer.draw(game.frame, game.transforms);
      await save(v, 'shot');
    }
  }
}
const poses = [
  ['home', 0, 0, 0, 0],
  ['bench', 1.7, 3.83, 0, 0.52],
  ['walk', 0.3, 7.8, 0.62, 0.35],
];
for (let rep = 0; rep < (variants.length === 2 ? 4 : 1); rep++) {
  for (const pose of poses) for (const v of variants) await run(v, pose, rep);
  variants.reverse();
}
const results = { width, height, pitch };
for (const v of variants) results[v.tag] = { parity: v.renderer.parity, paths: v.paths };
writeFileSync(dir + '/profile.json', JSON.stringify(results));
process.exit(0);

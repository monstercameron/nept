// Freeze the actual poses at the seeded tour's lighting cuts. Hold the camera,
// bodies and animation clock still, while every transport and display phase runs.
// This isolates lighting response and sampling noise from intended motion.
import { openRange, assets } from '../range-native.mjs';
import { InteractiveRange } from '../../src/range/gameplay.js';

import { createRangePhysics } from '../../src/range/physics.js';
import { mkdirSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
const [tag = 'outages', source = 'src/range/renderer.js', size = '768', span = '192', choice = 'all'] =
  process.argv.slice(2);
const { RangeTour } = await import(pathToFileURL(source.replace(/renderer\.js$/, 'tour.js')));
const width = +size,
  height = (width * 9) / 16,
  n = width * height,
  settle = +span;
const noise = Math.min(60, Math.floor(settle / 3));
const seed = Number(process.env.TOUR_SEED ?? 23),
  grid = Number(process.env.SHADOW_GRID ?? 8);
if (width % 64 || height % 1 || settle < 48 || grid < 2) throw Error('Invalid acquisition settings');
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
const selection = choice.split(',').map(Number);
const { createRangeRenderer } = await import(pathToFileURL(source));
let probe,
  random = 23;
Math.random = () => (random = (Math.imul(random, 1664525) + 1013904223) >>> 0) / 4294967296;
const game = new InteractiveRange(assets);
game.physics = await createRangePhysics(game);
const tour = new RangeTour(game, seed);
const { renderer, output } = await openRange(
  width,
  height,
  {
    articulated: true,
    nedo: readFileSync('public/range/nedo/nedo-2026-12-08.bin').buffer,
    shadowProbe(device) {
      const buffer = device.createBuffer({
        size: n * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      probe = { buffer, code: readFileSync('tools/quality/outage-probe.wgsl', 'utf8'), samples: 0 };
      return probe;
    },
  },
  createRangeRenderer,
);
const { device } = renderer;
const read = device.createBuffer({ size: n * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const keys = [0, 1, 2, 3, 7, 11, 15, 23, 31, 47, 63, 95, 127, 191, 255, 383].filter(
  (i) => i < settle - noise,
);
const config = {
  width,
  height,
  settle,
  noise,
  keys,
  grid,
  seed,
  order: output.format.startsWith('bgra') ? 'BGRA' : 'RGBA',
  lights: tour.lights,
};
const meta = dir + '/settings.json';
const json = JSON.stringify(config, null, 2);
if (existsSync(meta) && readFileSync(meta, 'utf8') !== json) throw Error('Choose an unused output tag');
writeFileSync(meta, json);
async function sample(id, phase, strip) {
  game.frame[75] = strip;
  for (let i = 0; i < settle; i++) {
    const capture = i >= settle - noise || (phase !== 'on' && keys.includes(i));
    const shadow = i === settle - 1 || (phase !== 'on' && keys.includes(i));
    const oracle = i === settle - 1 || (phase !== 'on' && i === 0);
    probe.samples = oracle ? grid : shadow ? 1 : 0;
    if (shadow) {
      const enc = device.createCommandEncoder();
      enc.clearBuffer(probe.buffer);
      device.queue.submit([enc.finish()]);
    }
    renderer.draw(game.frame, game.transforms);
    if (!capture) {
      if (i % 8 === 0) await device.queue.onSubmittedWorkDone();
      continue;
    }
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: output }, { buffer: read, bytesPerRow: width * 4 }, [width, height]);
    if (shadow) enc.copyBufferToBuffer(probe.buffer, 0, read, n * 4, n * 4);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const path = dir + '/' + id + '-' + phase + '-' + i;
    const range = read.getMappedRange();
    writeFileSync(path + '.rgba', new Uint8Array(range, 0, n * 4));
    if (shadow) writeFileSync(path + '.shadows', new Uint8Array(range, n * 4, n * 4));
    read.unmap();
  }
}
let frame = -1;
for (const [id, event] of tour.lights.entries()) {
  if (choice !== 'all' && !selection.includes(id)) continue;
  if (existsSync(dir + '/' + id + '-done.json')) continue;
  const start = performance.now();
  // The last phase is a controlled restoration for measuring hysteresis.
  // The live tour keeps every previous outage until the lap resets.
  while (frame < Math.ceil(event.at * 60) || game.frame[70] || game.frame[79] > 0.01) {
    ++frame;
    tour.step(frame ? 1 / 60 : 0, 16 / 9);
  }
  game.frame.set([width, height], 68);
  renderer.restart();
  renderer.cloth.reset();
  const before = event.mask ^ (1 << (event.strip - 1));
  await sample(id, 'on', before);
  await sample(id, 'off', event.mask);
  await sample(id, 'back', before);
  const info = {
    id,
    frame,
    eye: game.eye.toArray(),
    strip: event.strip,
    seconds: (performance.now() - start) / 1000,
  };
  writeFileSync(dir + '/' + id + '-done.json', JSON.stringify(info));
  console.log(info);
}
game.physics.dispose();
device.destroy();
process.exit(0);

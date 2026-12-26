import { tune } from './tune.mjs';
// Paired lamp removal and respawn tests. Every sequence uses the same
// camera, animation pose, ray phases and cache age. Exclude the visible lamp.
import { openRange, Shoothouse, assets } from '../range-native.mjs';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { Vector3 } from 'three';

const [tag, source = 'src/range/renderer.js', style, lamps = '4,18,28,46', size = '768', span = '180'] =
  process.argv.slice(2);
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
const width = +size,
  height = (width * 9) / 16,
  warmup = Number(process.env.LAMP_WARMUP ?? 100);
const frames = [-1, 0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 60, 90, 120, 180, 240, 360].filter(
  (i) => i <= Number(span),
);
const { createRangeRenderer } = await import(pathToFileURL(source));
const opts = {};
if (process.env.REFLECTION_NET)
  opts.models = { ...assets.models, room: JSON.parse(readFileSync(process.env.REFLECTION_NET, 'utf8')) };
if (process.env.RESOLVE_NET) {
  opts.resolveModel = JSON.parse(readFileSync(process.env.RESOLVE_NET, 'utf8'));
  opts.resolveShader = readFileSync('tools/quality/resolve.wgsl', 'utf8');
}
if (style && style !== '-') {
  const look = JSON.parse(readFileSync(style)).look;
  const names = Object.keys(JSON.parse(readFileSync('tools/quality/ranges.json')));
  opts.coefficients = Object.fromEntries(
    names.map((k, i) => [k, 'f.look[' + (i >> 2) + '].' + 'xyzw'[i % 4]]),
  );
  opts.transformShader = tune(opts.coefficients);
  opts.values = names.map((k) => look[k]);
}
const { renderer, output } = await openRange(width, height, opts, createRangeRenderer);
const { device } = renderer,
  game = new Shoothouse(assets);
const read = device.createBuffer({
  size: width * height * 4,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});
// Also measure the residual from removing ordinary props with no emitted light.
const poses = {
  11: [1.66, 3.79, 0.025, 0.5],
  7: [-1.86, 3.58, 0.15, 0.46],
  14: [2.14, 3.66, -0.17, 0.38],
  16: [2.49, 3.24, 0.12, 0.31],
  4: [-1.52, 2.86, -0.225, 0.25],
  18: [1.45, 2.46, 0.18, 0.35],
  28: [0.52, 6.4, -0.24, 0.34],
  46: [1.65, 9.72, 0.2, 0.23],
};
const bgra = output.format.startsWith('bgra');
const report = { width, height, warmup, frames, lamps: {} };
async function capture() {
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: output }, { buffer: read, bytesPerRow: width * 4 }, [width, height]);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const data = new Uint8Array(read.getMappedRange());
  const luma = new Float32Array(width * height);
  for (let j = 0; j < luma.length; j++) {
    const k = j * 4;
    luma[j] = 0.2126 * data[k + (bgra ? 2 : 0)] + 0.7152 * data[k + 1] + 0.0722 * data[k + (bgra ? 0 : 2)];
  }
  read.unmap();
  return luma;
}
function silhouette(prop) {
  const lo = prop.node.geometry.boundingBox.min,
    hi = prop.node.geometry.boundingBox.max;
  const x = [],
    y = [];
  for (let k = 0; k < 8; k++) {
    const v = new Vector3(k & 1 ? hi.x : lo.x, k & 2 ? hi.y : lo.y, k & 4 ? hi.z : lo.z)
      .applyMatrix4(prop.node.matrixWorld)
      .applyMatrix4(game.vp);
    x.push((v.x + 1) * 0.5 * width);
    y.push((1 - v.y) * 0.5 * height);
  }
  const bounds = [
    Math.floor(Math.min(...x) - 5),
    Math.floor(Math.min(...y) - 5),
    Math.ceil(Math.max(...x) + 5),
    Math.ceil(Math.max(...y) + 5),
  ];
  if (bounds[2] < 1 || bounds[3] < 1 || bounds[0] >= width || bounds[1] >= height)
    throw Error('Off-screen fixture ' + prop.id);
  return bounds;
}
function analyze(on, off, trial, enabled, bounds) {
  const [left, top, right, bottom] = bounds;
  const local = [],
    control = [];
  const limit = width * 0.26;
  for (let j = 0; j < width * height; j++) {
    const x = j % width,
      y = Math.floor(j / width);
    const r = Math.hypot(Math.max(0, left - x, x - right), Math.max(0, top - y, y - bottom));
    if (r === 0) continue;
    if (r < limit && Math.abs(on[-1][j] - off[-1][j]) >= 8) local.push(j);
    else if (r > limit && Math.abs(on[-1][j] - off[-1][j]) < 0.5) control.push(j);
  }
  if (local.length < 100 || control.length < 100)
    throw Error('Insufficient coverage for the affected or control region');
  const metrics = {};
  for (const i of frames) {
    const ref = enabled ? on[i] : off[i];
    const out = trial[i];
    let err = 0,
      energy = 0,
      far = 0;
    const residuals = new Float32Array(local.length);
    for (let k = 0; k < local.length; k++) {
      const j = local[k];
      const d = Math.abs(out[j] - ref[j]);
      err += d;
      energy += Math.abs(on[i][j] - off[i][j]);
      residuals[k] = d;
    }
    for (const j of control) far += Math.abs(out[j] - ref[j]);
    residuals.sort();
    metrics[i] = {
      mae: err / local.length,
      remaining: err / Math.max(energy, 0.01),
      p95: residuals[Math.floor(0.95 * local.length)],
      control: far / control.length,
    };
  }
  return { receivers: local.length, control: control.length, metrics };
}
for (const id of lamps.split(',').map(Number)) {
  const [x, z, yaw, pitch] = poses[id];
  let bounds;
  async function sequence(initial, final) {
    game.reset();
    game.eye.set(x, 0.278, z);
    game.yaw = yaw;
    game.pitch = pitch;
    const prop = game.groups[id];
    const result = {};
    for (let i = -warmup; i <= frames.at(-1); i++) {
      game.clock = 1;
      prop.broken = !(i < 0 ? initial : final);
      prop.hit = prop.broken ? 0 : -100;
      game.update(0, width / height);
      if (!bounds) bounds = silhouette(prop);
      // Only the renderer reset clock advances. Keep the scene pose fixed.
      game.frame[67] = (i + warmup) / 60;
      game.frame.set([width, height], 68);
      renderer.draw(game.frame, game.transforms);
      if (frames.includes(i)) result[i] = await capture();
      else if (i % 6 === 0) await device.queue.onSubmittedWorkDone();
    }
    return result;
  }
  const on = await sequence(true, true),
    off = await sequence(false, false);
  const removed = await sequence(true, false),
    respawn = await sequence(false, true);
  if (process.env.LAMP_DEBUG === '1') {
    for (const [name, run] of Object.entries({ off, on, removed, respawn })) {
      for (const i of [0, 8, 60, frames.at(-1)]) {
        writeFileSync(dir + '/' + id + '-' + name + '-' + i + '.raw', Buffer.from(run[i].buffer));
      }
    }
  }
  const events = {
    off: analyze(on, off, removed, false, bounds),
    on: analyze(on, off, respawn, true, bounds),
  };
  report.lamps[id] = { bounds, ...events };
  for (const [name, { metrics, receivers }] of Object.entries(events)) {
    console.log(
      tag,
      id,
      name,
      receivers,
      'pixels, residual percent at frames 0, 8, 32, 60, last',
      [0, 8, 32, 60, frames.at(-1)].map((i) => (metrics[i]?.remaining * 100).toFixed(1)).join(' '),
    );
  }
  writeFileSync(dir + '/lamps.json', JSON.stringify(report, null, 2));
}
process.exit(0);

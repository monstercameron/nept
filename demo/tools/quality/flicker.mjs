// Long-horizon temporal stability. Do not skip any ray/cache phases or
// change the renderer when the camera is stationary.
import { openRange, Shoothouse, assets } from '../range-native.mjs';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { simulate } from './paths.mjs';
import { shadowFeedback } from './shadow-feedback.mjs';

const [
  tag,
  source = 'src/range/renderer.js',
  selection = 'still,near,rack,steel,lights',
  size = '960',
  length = '600',
] = process.argv.slice(2);
const width = +size,
  height = (width * 9) / 16,
  frames = +length,
  warmup = 128;
if (width % 64 || width < 64 || !Number.isInteger(frames) || frames < 64)
  throw Error('Invalid stability dimensions');
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
const options = {};
const feedback = process.env.SHADOW_FEEDBACK;
if (feedback) options.shadowCrossings = feedback === 'crossing';
if (feedback && feedback !== 'crossing') options.transformShader = (code) => shadowFeedback(code, feedback);
if (process.env.REFLECTION_NET)
  options.models = { ...assets.models, room: JSON.parse(readFileSync(process.env.REFLECTION_NET, 'utf8')) };
if (process.env.RESOLVE_NET) {
  options.resolveModel = JSON.parse(readFileSync(process.env.RESOLVE_NET, 'utf8'));
  options.resolveShader = readFileSync('tools/quality/resolve.wgsl', 'utf8');
}
const { createRangeRenderer } = await import(pathToFileURL(source));
const { renderer, output } = await openRange(width, height, options, createRangeRenderer);
const { device } = renderer;
const n = width * height;
const read = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const a = output.format.startsWith('bgra') ? 2 : 0,
  b = 2 - a;
const summary = { width, height, warmup, frames, feedback, poses: {} };
for (const pose of selection.split(',')) {
  const game = new Shoothouse(assets);
  for (let i = -24; i <= 0; i++) simulate(game, pose, i, width, height);
  renderer.restart?.();
  const sum = new Float64Array(n),
    squares = new Float64Array(n);
  const min = new Float32Array(n).fill(256),
    max = new Float32Array(n);
  const previous = new Float32Array(n),
    first = new Float32Array(n);
  const drift = [],
    start = performance.now();
  let changes = 0,
    abrupt = 0,
    major = 0,
    peak = 0;
  for (let i = -warmup; i < frames; i++) {
    if (i === -warmup) game.frame[67] = 0;
    else game.frame[67] = 1;
    renderer.draw(game.frame, game.transforms);
    if (i < 0) {
      if (i % 6 === 0) await device.queue.onSubmittedWorkDone();
      continue;
    }
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: output }, { buffer: read, bytesPerRow: width * 4 }, [width, height]);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const rgb = new Uint8Array(read.getMappedRange());
    const checkpoint = (i + 1) % 60 === 0 || i === frames - 1;
    let diff = 0,
      level = 0;
    for (let j = 0, k = 0; j < n; j++, k += 4) {
      const value = 0.2126 * rgb[k + a] + 0.7152 * rgb[k + 1] + 0.0722 * rgb[k + b];
      min[j] = Math.min(min[j], value);
      max[j] = Math.max(max[j], value);
      sum[j] += value;
      squares[j] += value * value;
      if (i) {
        const d = Math.abs(value - previous[j]);
        changes += d;
        peak = Math.max(peak, d);
        abrupt += Number(d > 1.001);
        major += Number(d > 5);
      } else first[j] = value;
      previous[j] = value;
      if (checkpoint) {
        diff += Math.abs(value - first[j]);
        level += value;
      }
    }
    if (checkpoint) drift.push({ frame: i + 1, mean: level / n, fromFirst: diff / n });
    read.unmap();
  }
  const sd = new Float32Array(n),
    span = new Float32Array(n);
  let noisy = 0,
    range5 = 0,
    energy = 0,
    sdSum = 0;
  for (let j = 0; j < n; j++) {
    sd[j] = Math.sqrt(Math.max(0, squares[j] / frames - (sum[j] / frames) ** 2));
    span[j] = max[j] - min[j];
    noisy += Number(sd[j] > 1);
    range5 += Number(span[j] > 5);
    energy += sd[j] ** 2;
    sdSum += sd[j];
  }
  writeFileSync(dir + '/' + pose + '-sd.f32', new Uint8Array(sd.buffer));
  sd.sort();
  span.sort();
  const result = {
    meanDelta: changes / (n * (frames - 1)),
    over1Pct: (100 * abrupt) / (n * (frames - 1)),
    over5Pct: (100 * major) / (n * (frames - 1)),
    peakDelta: peak,
    rmsSD: Math.sqrt(energy / n),
    meanSD: sdSum / n,
    p99SD: sd[Math.floor(0.99 * n)],
    p999SD: sd[Math.floor(0.999 * n)],
    above1SDPct: (noisy * 100) / n,
    p99Range: span[Math.floor(0.99 * n)],
    range5Pct: (range5 * 100) / n,
    maxRange: span[n - 1],
  };
  summary.poses[pose] = { ...result, drift };
  writeFileSync(dir + '/flicker.json', JSON.stringify(summary, null, 2));
  console.log(
    pose,
    'seconds',
    ((performance.now() - start) / 1000).toFixed(1),
    'MAD, RMS deviation, P99, range>5%, peak range',
    ['meanDelta', 'rmsSD', 'p99SD', 'range5Pct', 'maxRange'].map((k) => result[k].toFixed(4)).join(' '),
  );
}
process.exit(0);

// Replay a single Jolt trajectory and the same impulses on two independent
// renderers. Alternate which renderer goes first. Never time readback.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { displayDifference } from './paired-summary.mjs';
import { tourProfile } from './tour-profile.mjs';
import { analyticPreset, fixedRules } from '../../src/range/presets.js';
import { replayEffects } from './replay-effects.mjs';
import { halfTrace } from './half-trace.mjs';
import { shadowFeedback } from './shadow-feedback.mjs';
import { InteractiveRange } from '../../src/range/gameplay.js';
import { createRangePhysics } from '../../src/range/physics.js';
import { RangeTour } from '../../src/range/tour.js';

const [tag, widthText = '1920', timeText = '60', control = 'fixed'] = process.argv.slice(2);
const traversal = ['spatial', 'direction', 'first', 'spatial+first', 'direction+first', 'repeat'].includes(
  control,
);
const feedback = ['shadow-trail', 'shadow-repeat', 'shadow-cross'].includes(control);
const stationary = feedback && process.env.PAIR_STATIC === '1';
// Current range comparisons keep the same traversal, shutter, shadow repair
// and reactive fabric. Non-neural arms use the classical fabric sweeps alone.
const range = ['range-fixed', 'range-analytic', 'range-repeat', 'range-half'].includes(control);
const trial = traversal || feedback || range;
const verify = process.env.PAIR_VERIFY === '1';
const reverse = process.env.PAIR_REVERSE === '1';
const createTrialFirst = trial && process.env.PAIR_CREATE_TRIAL_FIRST === '1';
if (verify && !traversal && !range) throw Error('Use traversal or range controls for image comparison');
const width = Number(widthText),
  height = (width * 9) / 16,
  frames = Number(timeText) * 60;
if (!tag || width % 64 || width < 64 || frames % 60 || frames < 120 || frames > 3600)
  throw Error('Expected TAG WIDTH SECONDS [control]');
process.env.RANGE_CLOTH = '1';
const { assets, openRange } = await import('../range-native.mjs');
const out = '.research/range-quality/' + tag;
mkdirSync('.research/range-quality', { recursive: true });
mkdirSync(out);
let seed = 23;
Math.random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
const game = new InteractiveRange(assets);
game.physics = await createRangePhysics(game);
const tour = new RangeTour(game, 23);
const runs = [];
const checked = [];
const differences = [];
const sharedAtlas = trial && process.env.PAIR_SEPARATE !== '1' ? {} : undefined;
for (const mode of createTrialFirst ? [control, 'learned'] : ['learned', control]) {
  const dir = out + '/' + mode;
  mkdirSync(dir);
  let timer;
  const crossing = range || mode === 'shadow-cross';
  const analytic = mode === 'analytic' || mode === 'range-analytic';
  const fixed = analytic || mode === 'range-fixed';
  const { renderer, output } = await openRange(width, height, {
    shadowCrossings: crossing,
    nedoIterations: range && fixed ? 0 : 2,
    sharedAtlas,
    articulated: true,
    motionBlur: trial,
    pacer: { unlocked: trial },
    traversal:
      feedback || range
        ? 'direction+first'
        : traversal && mode !== 'learned' && mode !== 'repeat'
          ? mode
          : 'original',
    transformShader:
      mode === 'range-half'
        ? halfTrace
        : control === 'shadow-trail'
          ? (code) => shadowFeedback(code, mode === 'shadow-trail' ? 'candidate' : 'baseline')
          : undefined,
    controls: fixedRules(fixed ? 'fixed' : trial ? 'learned' : mode),
    disableResolve: analytic,
    ...(mode === 'range-analytic' ? analyticPreset() : {}),
    profile: (device, keys) => (timer = tourProfile(device, keys, frames)),
  });
  if (sharedAtlas) {
    if (renderer.device !== sharedAtlas.device || sharedAtlas.maps.length !== assets.images.length)
      throw Error('Material atlas was not shared');
    // queue.writeTexture has copied the pixels. Release the CPU copies too.
    for (const image of assets.images) image.data = null;
  }
  const read = verify
    ? renderer.device.createBuffer({
        size: width * height * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      })
    : null;
  const { setupMs } = renderer.schedule;
  runs.push({ mode, dir, renderer, timer, blocks: [], output, read, setupMs });
}
// Control creation order independently of the alternating submission order.
if (createTrialFirst) runs.reverse();
async function compare(run, index, baseline) {
  const {
    read,
    output,
    renderer: { device },
  } = run;
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: output }, { buffer: read, bytesPerRow: width * 4 }, [width, height]);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const pixels = Buffer.from(read.getMappedRange());
  if (!baseline.has(index)) baseline.set(index, Buffer.from(pixels));
  else {
    const prior = baseline.get(index);
    if (range) differences.push({ frame: index, ...displayDifference(prior, pixels) });
    else if (!pixels.equals(prior)) {
      let changed = 0,
        peak = 0;
      for (let i = 0; i < pixels.length; i++)
        if (pixels[i] !== prior[i]) {
          changed++;
          peak = Math.max(peak, Math.abs(prior[i] - pixels[i]));
        }
      throw Error('Frame ' + index + ' differs at ' + changed + ' channels, peak ' + peak);
    }
    checked.push(index);
    baseline.delete(index);
  }
  read.unmap();
}
let fixedCamera;
let events = [],
  previous = 0,
  shots = 0;
function record(name) {
  return (...args) => events.push([name, args.map((a) => a?.clone?.() ?? a)]);
}
game.cloth = { shoot: record('shoot'), push: record('push'), reset: record('reset') };
for (let first = 0; first < frames; first += 60) {
  const block = [];
  for (let i = first; i < first + 60; i++) {
    events = [];
    if (tour.step(i ? 1 / 60 : 0, 16 / 9)) shots++;
    game.frame.set([width, height], 68);
    const frame = game.frame.slice(),
      mask = frame[75];
    if (stationary) {
      fixedCamera ??= frame.slice();
      frame.set(fixedCamera.subarray(0, 48));
      frame.set(fixedCamera.subarray(64, 67), 64);
    }
    const info = { time: i / 60, mask, switched: mask !== previous, lamp: frame[76], flash: frame[70] };
    previous = mask;
    block.push({
      frame,
      info,
      transforms: game.transforms.slice(),
      fx: replayEffects(game),
      events,
    });
  }
  const baseline = new Map();
  for (const run of Boolean(first % 120) !== reverse ? [...runs].reverse() : runs) {
    const { renderer, timer } = run;
    await renderer.device.queue.onSubmittedWorkDone();
    const start = performance.now();
    for (const [i, { frame, transforms, info, fx, events }] of block.entries()) {
      for (const [name, args] of events) renderer.cloth[name](...args);
      timer.frame(info);
      renderer.draw(frame, transforms, 0, fx);
      if (verify && (i % 13 === 0 || info.switched || info.flash > 0 || i === 59))
        await compare(run, first + i, baseline);
      if (i % 6 === 5) await renderer.device.queue.onSubmittedWorkDone();
    }
    run.blocks.push(performance.now() - start);
  }
  if (baseline.size) throw Error('Missing comparison frames');
  if (first % 600 === 0) console.log('paired second', first / 60);
}
game.physics.dispose();
const report = { width, height, seed: 23, frames, shots, blockFrames: 60, excludedBlocks: 1, runs: {} };
if (trial) Object.assign(report, { reverse, verify, checked, sharedAtlas: !!sharedAtlas, createTrialFirst });
if (feedback) report.stationary = stationary;
if (range && verify) report.differences = differences;
for (const { dir, mode, renderer, timer, blocks, read, setupMs } of runs) {
  await timer.save(dir, { mode, width, height, frames, shots });
  const data = JSON.parse(readFileSync(dir + '/frames.json'));
  if (data.length !== frames) throw Error('Unpaired frames');
  const gpu = blocks.map((_, i) => data.slice(60 * i, 60 * (i + 1)).reduce((s, r) => s + r.total, 0) / 60);
  const mean = (a) => a.slice(1).reduce((s, t) => s + t, 0) / (a.length - 1);
  const { jobs, total, bands } = renderer.schedule;
  report.runs[mode] = {
    jobs,
    total,
    bands,
    blocks,
    gpu,
    ms: mean(blocks) / 60,
    fps: 60000 / mean(blocks),
    gpuMs: mean(gpu),
  };
  if (range) {
    report.runs[mode].nedoIterations = renderer.cloth.iterations;
  }
  if (trial) {
    const row = report.runs[mode];
    row.vertices = total;
    row.setupMs = setupMs;
    const measured = data.slice(60);
    const quantile = (vs, q) => vs[Math.floor((vs.length - 1) * q)];
    for (const key of ['total', 'gather', 'trace', 'temporal']) {
      const values = measured.map((r) => r[key]).sort((a, b) => a - b);
      row[key] = {
        mean: values.reduce((a, b) => a + b, 0) / values.length,
        median: quantile(values, 0.5),
        p95: quantile(values, 0.95),
      };
    }
    if (verify) {
      delete row.blocks;
      delete row.fps;
      delete row.ms;
    }
  }
  read?.destroy();
}
for (const device of new Set(runs.map((r) => r.renderer.device))) device.destroy();
writeFileSync(out + '/paired.json', JSON.stringify(report, null, 2) + '\n');
if (verify) console.log(range ? 'Compared frames' : 'Exact pixel matches', checked.length);
else
  for (const [mode, r] of Object.entries(report.runs))
    console.log(mode, r.fps, r.gpuMs, r.gather?.mean, r.trace?.mean);
process.exit(0);

// Replay a single Jolt trajectory and the same impulses on two independent
// renderers. Alternate which GPU gets the first block. Never time readback.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { tourProfile } from './tour-profile.mjs';
import { fixedRules } from './fixed-rules.mjs';
import { InteractiveRange } from '../../src/range/gameplay.js';
import { createRangePhysics } from '../../src/range/physics.js';
import { RangeTour } from '../../src/range/tour.js';

const [tag, widthText = '1920', timeText = '60', control = 'fixed'] = process.argv.slice(2);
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
for (const mode of ['learned', control]) {
  const dir = out + '/' + mode;
  mkdirSync(dir);
  let timer;
  const { renderer } = await openRange(width, height, {
    articulated: true,
    controls: fixedRules(mode === 'analytic' ? 'fixed' : mode),
    disableResolve: mode === 'analytic',
    profile: (device, keys) => (timer = tourProfile(device, keys, frames)),
  });
  runs.push({ mode, dir, renderer, timer, blocks: [] });
}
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
    const info = { time: i / 60, mask, switched: mask !== previous, lamp: frame[76], flash: frame[70] };
    previous = mask;
    block.push({
      frame,
      info,
      transforms: game.transforms.slice(),
      fx: {
        fx: game.fx.map((b) =>
          b.shard ? { ...b, p: b.p.clone(), v: b.v.clone(), axis: b.axis?.clone() } : b,
        ),
        zoom: game.zoom,
        blasts: game.blasts.map((b) => ({ ...b })),
        marks: game.marks.slice(),
        bodies: game.bodies.map((b) => ({ ...b, p: b.p.clone(), axis: b.axis?.clone() })),
      },
      events,
    });
  }
  for (const run of first % 120 ? [...runs].reverse() : runs) {
    const { renderer, timer } = run;
    await renderer.device.queue.onSubmittedWorkDone();
    const start = performance.now();
    for (const [i, { frame, transforms, info, fx, events }] of block.entries()) {
      for (const [name, args] of events) renderer.cloth[name](...args);
      timer.frame(info);
      renderer.draw(frame, transforms, 0, fx);
      if (i % 6 === 5) await renderer.device.queue.onSubmittedWorkDone();
    }
    run.blocks.push(performance.now() - start);
  }
  if (first % 600 === 0) console.log('paired second', first / 60);
}
game.physics.dispose();
const report = { width, height, seed: 23, frames, shots, blockFrames: 60, excludedBlocks: 1, runs: {} };
for (const { dir, mode, renderer, timer, blocks } of runs) {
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
  renderer.device.destroy();
}
writeFileSync(out + '/paired.json', JSON.stringify(report, null, 2) + '\n');
for (const [mode, r] of Object.entries(report.runs)) console.log(mode, r.fps, r.gpuMs);
process.exit(0);

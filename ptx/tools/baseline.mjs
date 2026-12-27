// Wall-clock throughput of the WebGPU renderer on the tour the PTX host plays.
// The game is simulated before the clock starts, as the host replays recorded
// state too. Run from NePT-WebGPU/demo: node ../ptx/tools/baseline.mjs <warmup> <frames>
import { InteractiveRange } from '../../demo/src/range/gameplay.js';
import { createRangePhysics } from '../../demo/src/range/physics.js';
import { RangeTour } from '../../demo/src/range/tour.js';
import { replayEffects } from '../../demo/tools/quality/replay-effects.mjs';

process.env.RANGE_CLOTH = '1';
const { assets, openRange } = await import('../../demo/tools/range-native.mjs');
const [warmup, count] = [Number(process.argv[2] ?? 60), Number(process.argv[3] ?? 3540)];
const depth = Number(process.env.DEPTH ?? 16);
const width = 1920;
const height = 1080;

let seed = 23;
Math.random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
const game = new InteractiveRange(assets);
game.physics = await createRangePhysics(game);
const tour = new RangeTour(game, 23);
let calls = [];
const keep = (name) => (...a) => calls.push([name, a.map((x) => (typeof x === 'object' && x ? { x: x.x, y: x.y, z: x.z } : x))]);
game.cloth = { shoot: keep('shoot'), push: keep('push'), reset: keep('reset') };
const frames = [];
for (let i = 0; i < warmup + count; i++) {
  calls = [];
  tour.step(i ? 1 / 60 : 0, 16 / 9);
  game.frame.set([width, height], 68);
  frames.push({ frame: game.frame.slice(), transforms: game.transforms.slice(), effects: replayEffects(game), calls });
}
game.physics.dispose();

const { renderer } = await openRange(width, height, {
  shadowCrossings: true,
  nedoIterations: 2,
  articulated: true,
  motionBlur: true,
  pacer: { unlocked: true },
  traversal: 'direction+first',
});
const { queue } = renderer.device;
const done = [];
const waiting = [];
let submit = 0;
let start = 0;
for (let i = 0; i < frames.length; i++) {
  if (i === warmup) {
    await queue.onSubmittedWorkDone();
    start = performance.now();
  }
  const f = frames[i];
  const from = performance.now();
  for (const [name, a] of f.calls) renderer.cloth[name](...a);
  renderer.draw(f.frame, f.transforms, 0, f.effects);
  if (i >= warmup) submit += performance.now() - from;
  // Enough frames in flight that the GPU never runs dry.
  waiting.push(queue.onSubmittedWorkDone().then(() => (done[i] = performance.now())));
  if (waiting.length > depth) await waiting.shift();
}
await Promise.all(waiting);
const times = done.slice(warmup).map((t, k) => t - (k ? done[warmup + k - 1] : start));
console.log('RESULT ' + JSON.stringify({ ms: (done.at(-1) - start) / count, submit: submit / count, times }));
process.exit(0);

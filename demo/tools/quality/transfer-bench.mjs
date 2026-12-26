// Interleave complete, sequential blocks on a frozen pose. GPU timestamps
// exclude copies and reference uploads. Measure image changes separately.
import { openRange, assets } from '../range-native.mjs';
import { InteractiveRange } from '../../src/range/gameplay.js';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { tourProfile } from './tour-profile.mjs';
import { transferShader, testMasks, freeze, markRelit } from './transfer.mjs';
import { directHistory } from './direct-history.mjs';
import { fingerprint } from './transport-settings.mjs';

const [tag, pixels = '960', length = '24', repeats = '2'] = process.argv.slice(2);
const width = Number(pixels),
  height = (width * 9) / 16,
  steps = Number(length),
  cycles = Number(repeats);
if (
  !/^[a-z0-9_-]+$/i.test(tag ?? '') ||
  !Number.isInteger(width) ||
  width < 64 ||
  width % 64 ||
  !Number.isInteger(steps) ||
  steps < 8 ||
  !Number.isInteger(cycles) ||
  cycles < 1 ||
  cycles > 6 ||
  assets.nedo
)
  throw Error('Expected TAG WIDTH STEPS CYCLES, stationary geometry only');
const root = '.research/range-quality/' + tag;
const fit = JSON.parse(readFileSync(root + '/fit.json'));
const meta = fit.captures.holdout;
if (JSON.stringify(testMasks) !== JSON.stringify(meta.masks)) throw Error('Unexpected test set');
const game = new InteractiveRange(assets);
if (freeze(game, width, height) !== meta.poseHash) throw Error('Camera or scene pose changed');
const frames = (1 + testMasks.length * cycles) * steps;
const snapshots = [1, 4, steps];
const screenSteps = [1, 2, 3, 4, steps - 1, steps];
const directTest = process.env.TRANSFER_DIRECT === '1';
const candidate = process.env.TRANSFER_CANDIDATE;
const live = readFileSync(new URL('../../src/range/transport.wgsl', import.meta.url), 'utf8');
const trial = candidate ? readFileSync(candidate, 'utf8') : undefined;
if (candidate && (!directTest || trial === live)) throw Error('Expected a distinct direct-light candidate');
const screenOnly = process.env.TRANSFER_SCREEN === '1';
if (screenOnly && (!candidate || cycles !== 1)) throw Error('Screening requires a single candidate cycle');
const targets = screenOnly
  ? ['candidate']
  : candidate
    ? ['sparse', 'candidate']
    : directTest
      ? ['sparse', 'age', 'strata']
      : ['sparse', 'affine', 'pairs'];
const out =
  root +
  (screenOnly ? '/screen-' : candidate ? '/trial-' : directTest ? '/direct-' : '/bench-') +
  width +
  '-' +
  steps +
  '-' +
  cycles;
mkdirSync(out, { recursive: true });
writeFileSync(
  out + '/settings.json',
  JSON.stringify(
    {
      width,
      height,
      steps,
      cycles,
      frames,
      snapshots,
      screenSteps,
      targets,
      screenOnly,
      masks: testMasks,
      candidate: trial && fingerprint(Buffer.from(trial)),
    },
    null,
    2,
  ),
);
async function create(name) {
  let timer, raw;
  const target = name === 'reference';
  const model = fit[name];
  const dir = out + '/' + name;
  mkdirSync(dir, { recursive: true });
  const options = {
    articulated: true,
    observe(_, mesh, n) {
      if (n !== meta.vertices || fingerprint(mesh) !== meta.meshHash) throw Error('Scene topology changed');
    },
    observeIndirect(buffer) {
      raw = buffer;
    },
    ...(target ? { field: {} } : { profile: (device, keys) => (timer = tourProfile(device, keys, frames)) }),
  };
  if (name === 'candidate') {
    options.transformShader = (code) => {
      if (!code.includes(live)) throw Error('Missing original transport kernel');
      return code.replace(live, () => trial);
    };
  } else if (directTest && !target && name !== 'sparse')
    options.transformShader = (code) => directHistory(code, name);
  if (model) {
    options.seedLinks = (device, buffer) => {
      const table = readFileSync(root + '/' + name + '.bin');
      if (buffer.size !== table.byteLength || table.byteLength !== model.bytes) throw Error('Invalid table');
      device.queue.writeBuffer(buffer, 0, table);
    };
    options.transformShader = (code) => transferShader(code, model.terms);
  }
  const { renderer, output } = await openRange(width, height, options);
  const { device } = renderer;
  const screenBytes = width * height * 4;
  const read = device.createBuffer({
    size: screenBytes + raw.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  async function save(stem, copyField) {
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: output }, { buffer: read, bytesPerRow: width * 4 }, [width, height]);
    if (copyField) enc.copyBufferToBuffer(raw, 0, read, screenBytes, raw.size);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const mapped = read.getMappedRange();
    const color = new Uint8Array(mapped, 0, screenBytes);
    if (!color.some((x, i) => i % 4 !== 3 && x > 32)) throw Error('No framebuffer');
    writeFileSync(dir + '/' + stem + '.rgba', color);
    if (copyField) writeFileSync(dir + '/' + stem + '.f32', new Uint8Array(mapped, screenBytes));
    read.unmap();
  }
  let count = 0,
    prior;
  return {
    name,
    dir,
    device,
    timer,
    format: output.format,
    async run(mask, previous, capture) {
      game.frame[75] = mask;
      let settled;
      if (target) {
        const bytes = readFileSync(root + '/holdout/' + mask + '.camera');
        settled = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
        options.field.bytes = prior ? markRelit(prior, settled) : settled;
        prior = settled;
      }
      for (let step = 1; step <= steps; step++) {
        if (target && step === 2) options.field.bytes = settled;
        timer?.frame({ time: count++ / 60, mask, switched: step === 1 && mask !== previous, step });
        renderer.draw(game.frame, game.transforms);
        if (capture && screenSteps.includes(step))
          await save(mask + '-' + step, !target && snapshots.includes(step));
        else if (step % 6 === 0) await device.queue.onSubmittedWorkDone();
      }
      await device.queue.onSubmittedWorkDone();
    },
  };
}
// The dense reference receives the same sequence of masks, frame history,
// camera, reflection filter, tone mapper, antialiasing and display jitter.
const ref = await create('reference');
const warm = testMasks.at(-1);
await ref.run(warm, warm, false);
let last = warm;
for (const mask of testMasks) {
  await ref.run(mask, last, true);
  last = mask;
}
ref.device.destroy();
const arms = [];
for (const name of targets) {
  const arm = await create(name);
  if (arm.format !== ref.format) throw Error('Incompatible screen format');
  await arm.run(warm, warm, false);
  arms.push(arm);
}
last = warm;
for (let i = 0; i < cycles * testMasks.length; i++) {
  const mask = testMasks[i % testMasks.length];
  const order = (i + Math.floor(i / testMasks.length)) % 2 ? [...arms].reverse() : arms;
  for (const arm of order) await arm.run(mask, last, i < testMasks.length);
  last = mask;
  console.log('block', i + 1, mask);
}
for (const arm of arms) {
  await arm.timer.save(arm.dir, { width, height, frames, steps, cycles, name: arm.name, format: arm.format });
  arm.device.destroy();
}
process.exit(0);

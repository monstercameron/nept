import { pathToFileURL } from 'node:url';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { assets, openRange, Shoothouse } from './range-native.mjs';
const [mode = 'train', checkpoint] = process.argv.slice(2).filter((s) => s !== '--invalidate');
if (!['train', 'valid', 'test', 'bench', 'sequence'].includes(mode))
  throw Error('Expected train, valid, test, sequence or bench');
const bench = mode === 'bench',
  width = bench ? 1280 : mode === 'test' ? 768 : 512,
  height = (width * 9) / 16;
const models = { ...assets.models, shadow: null };
const variant = checkpoint === 'reference' ? 1 : checkpoint === 'fixed' ? 2 : 0;
if (bench && variant) throw Error('Benchmark accepts checkpoint files only');
if (checkpoint && !variant) models.shadow = JSON.parse(readFileSync(checkpoint));
const label = checkpoint ? checkpoint.split(/[\\/]/).pop().split('.')[0] : 'analytic';
const invalidateShadows = process.argv.includes('--invalidate');
const dir = '.research/shadow-data/' + mode + '-' + label + (invalidateShadows ? '-reset' : '');
mkdirSync(dir, { recursive: true });
const bytes = width * height * 48;
let probe, read, frame;
function shadowProbe(device) {
  const buffer = device.createBuffer({
    size: bytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  read = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  if (mode === 'test')
    frame = device.createBuffer({
      size: width * height * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  probe = {
    buffer,
    variant,
    code: readFileSync(process.env.SHADOW_PROBE ?? 'tools/shadow-probe.wgsl', 'utf8'),
    samples: 0,
  };
  return probe;
}
const factory = process.env.RANGE_RENDERER
  ? (await import(pathToFileURL(process.env.RANGE_RENDERER))).createRangeRenderer
  : undefined;
const { renderer, output } = await openRange(
  width,
  height,
  { models, invalidateShadows, shadowProbe: bench ? undefined : shadowProbe },
  factory,
);
const { device } = renderer;
console.log(mode, label, 'parity', renderer.parity);
const game = new Shoothouse(assets);
// Split by entire camera path. A final integer selects a prop to remove.
const paths = {
  train: [
    [0, 0.18, 0, 0, 0],
    [-1.8, 3.6, 0, 0.49, 7],
    [2, 3.48, 0, 0.43, 12],
    [-0.85, 5.55, 0.48, 0.35, 0],
    [0.05, 7.3, -0.3, 0.51, 28],
    [-3.6, 7.65, -0.38, 0.24, 0],
    [2.1, 8.4, 0.25, 0.34, 0],
    [3.6, 10.8, -0.7, 0.17, 0],
    [-1, 12.4, 0.35, 0.48, 0],
    [1, 16.3, 2.92, 0.35, 0],
    [0, 4.1, 1.45, 0.43, 0],
    [-3.45, 2, 0.57, 0.48, 5],
  ],
  valid: [
    [-0.35, 2.6, -0.39, 0.24, 8],
    [1.2, 6.2, -0.48, 0.38, 0],
    [-3.8, 12.5, 1.23, 0.22, 0],
  ],
  test: [
    [1.7, 3.83, 0, 0.52, 11],
    [-1.75, 1.65, 0.33, 0.27, 0],
    [0.3, 7.8, 0.62, 0.35, 0],
    [2.35, 14.1, -2.6, 0.42, 0],
    [-2.6, 9.1, -1.18, 0.43, 0],
  ],
};
async function save(name) {
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(probe.buffer, 0, read, 0, bytes);
  if (frame)
    enc.copyTextureToBuffer({ texture: output }, { buffer: frame, bytesPerRow: width * 4 }, [width, height]);
  device.queue.submit([enc.finish()]);
  if (frame) {
    await frame.mapAsync(GPUMapMode.READ);
    writeFileSync(dir + '/' + name + '.rgba', new Uint8Array(frame.getMappedRange()));
    frame.unmap();
  }
  await read.mapAsync(GPUMapMode.READ);
  const data = new Float32Array(read.getMappedRange());
  let end = 0;
  for (let i = 0; i < data.length; i += 12)
    if (data[i + 10] > 0) {
      data.copyWithin(end, i, i + 12);
      end += 12;
    }
  if (!end) throw Error('No receivers');
  writeFileSync(dir + '/' + name + '.bin', new Uint8Array(data.buffer, 0, 4 * end));
  read.unmap();
}
const times = [];
for (const [id, [x, z, yaw, pitch, remove]] of paths[
  bench ? 'test' : mode === 'sequence' ? 'train' : mode
].entries()) {
  game.reset();
  game.frame.set([width, height], 68);
  const frames = bench ? 76 : 28;
  for (let i = 0; i < frames; i++) {
    if (bench && i === 16) await device.queue.onSubmittedWorkDone();
    const start = performance.now();
    const travel = (id % 3 === 1 ? 0.011 : id % 3 === 2 ? 0.029 : 0) * i;
    game.eye.set(x + travel, 0.278, z);
    game.yaw = yaw - travel * 0.22;
    game.pitch = pitch;
    if (remove && i === 17) {
      game.groups[remove].broken = true;
      game.groups[remove].hit = game.clock;
    }
    game.update(i ? 1 / 60 : 0, width / height);
    if (!bench) {
      probe.samples =
        mode === 'sequence' ? 4 : [9, 13, 16, 17, 18, 21, 26].includes(i) ? (mode === 'test' ? 8 : 4) : 0;
      if (probe.samples) {
        const enc = device.createCommandEncoder();
        enc.clearBuffer(probe.buffer);
        device.queue.submit([enc.finish()]);
      }
    }
    renderer.draw(game.frame, game.transforms);
    if (bench) {
      await device.queue.onSubmittedWorkDone();
      if (i >= 16) times.push(performance.now() - start);
    } else if (probe.samples) await save(id + '-' + i);
    else if (i % 4 === 3) await device.queue.onSubmittedWorkDone();
  }
  console.log('path', id);
}
if (bench) {
  times.sort((a, b) => a - b);
  console.log('ms (synchronized)', { median: times[150], p95: times[285] });
  writeFileSync(dir + '/times.json', JSON.stringify(times));
}
process.exit(0);

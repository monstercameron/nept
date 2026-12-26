// Compare the live 30 Hz presentation with a box shutter sampled at many
// separately rendered poses. Use only continuous paths with no input events.
import { openRange, Shoothouse, assets, python } from '../range-native.mjs';
import { mkdirSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { paths, simulate } from './paths.mjs';
const [
  tag,
  size = '960',
  length = '12',
  samples = '15',
  source = 'src/range/renderer.js',
  selection = 'still,rack,walk,arc,slider,sprint,turn,whip',
] = process.argv.slice(2);
const width = Number(size),
  height = (width * 9) / 16,
  frames = Number(length),
  taps = Number(samples);
if (
  !tag ||
  width % 64 ||
  width < 64 ||
  !Number.isInteger(frames) ||
  frames < 1 ||
  !Number.isInteger(taps) ||
  taps < 3
)
  throw Error('Expected TAG WIDTH FRAMES SAMPLES [source] [paths]');
paths.whip = { eye: [-0.25, 0.35, 2], at: [-0.46, 0.18], pan: 0.031 };
const dir = '.research/range-quality/' + tag;
const keys = selection.split(',');
mkdirSync(dir, { recursive: true });
const factory = (await import(pathToFileURL(source))).createRangeRenderer;
const info = { width, height, frames, taps, keys };
const game = new Shoothouse(assets);
const pixels = width * height;
let stable;
const { renderer, output } = await openRange(
  width,
  height,
  {
    motionBlur: true,
    capture: (rt) => {
      stable = rt[7];
    },
  },
  factory,
);
info.bgra = output.format.startsWith('bgra');
const { device } = renderer;
const stage = device.createBuffer({
  size: pixels * 12,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});
const rgb = new Uint8ClampedArray(pixels * 3);
const sum = new Float32Array(pixels * 3);
const half = new Float32Array(65536);
for (let i = 0; i < 65536; i++)
  half[i] = Math.min(1, Math.max(0, new Float16Array(new Uint16Array([i]).buffer)[0]));
function draw(key, time) {
  game.clock = 2 + (time - 1) / 60;
  simulate(game, key, time, width, height);
  renderer.draw(game.frame, game.transforms);
}
async function read(name, sub) {
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: stable }, { buffer: stage, bytesPerRow: 8 * width }, [width, height]);
  if (sub === undefined)
    enc.copyTextureToBuffer(
      { texture: output },
      { buffer: stage, offset: 8 * pixels, bytesPerRow: 4 * width },
      [width, height],
    );
  device.queue.submit([enc.finish()]);
  await stage.mapAsync(GPUMapMode.READ);
  const bytes = stage.getMappedRange();
  const values = new Uint16Array(bytes, 0, pixels * 4);
  if (sub === undefined) writeFileSync(name + '.blur', new Uint8Array(bytes, pixels * 8));
  for (let i = 0, j = 0; i < pixels * 4; i += 4) {
    for (let k = 0; k < 3; k++, j++) {
      const x = half[values[i + k]];
      if (sub === undefined) rgb[j] = 255 * x;
      else sum[j] += x * x;
    }
  }
  stage.unmap();
  if (sub === undefined) writeFileSync(name + '.still', rgb);
  if (sub === taps - 1) {
    for (let j = 0; j < sum.length; j++) rgb[j] = 255 * Math.sqrt(sum[j] / taps);
    writeFileSync(name + '.ref', rgb);
    sum.fill(0);
  }
}
for (const key of keys) {
  const path = paths[key];
  if (!path || path.aim || path.remove || path.fire || path.reload)
    throw Error('Expected continuous camera path');
  for (const dense of [false, true]) {
    game.reset();
    renderer.restart();
    for (let j = -48; j < 0; j++) {
      draw(key, 12 + j * 2);
      if (j % 6 === 0) await device.queue.onSubmittedWorkDone();
    }
    for (let j = 0; j < frames; j++) {
      const time = 12 + j * 2,
        name = dir + '/' + key + '-' + j;
      if (!dense) {
        draw(key, time);
        await read(name);
      } else
        for (let k = 0; k < taps; k++) {
          draw(key, time + (k + 0.5) / taps - 0.5);
          await read(name, k);
        }
    }
    console.log(key, dense ? 'reference' : 'live', frames);
  }
}
writeFileSync(dir + '/shutter.json', JSON.stringify(info));
device.destroy();
execFileSync(python, ['tools/quality/shutter-score.py', dir], { stdio: 'inherit' });
process.exit(0);

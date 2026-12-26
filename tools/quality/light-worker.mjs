import { tune } from './tune.mjs';
// Keep one native GPU device and geometry resident for the lighting search.
// Each trial starts from empty temporal history with identical sampling phases.
import { openRange, Shoothouse, assets } from '../range-native.mjs';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { createInterface } from 'node:readline';
import { once } from 'node:events';
import { simulate } from './paths.mjs';

const [source, size = '640', count = '32'] = process.argv.slice(2);
const width = Number(size),
  height = (width * 9) / 16,
  frames = Number(count);
if (width % 64 || width < 64 || !Number.isInteger(frames) || frames <= 0) throw Error('Invalid dimensions');
const ranges = JSON.parse(readFileSync(process.env.LIGHTING_RANGES ?? 'tools/quality/ranges.json', 'utf8'));
const values = new Float32Array(Object.values(ranges).map(([v]) => v));
const coefficients = Object.fromEntries(
  Object.keys(ranges).map((k, i) => [k, 'f.look[' + (i >> 2) + '].' + 'xyzw'[i % 4]]),
);
const { createRangeRenderer } = await import(pathToFileURL(source));
const { renderer, output } = await openRange(
  width,
  height,
  { values, coefficients, transformShader: tune(coefficients) },
  createRangeRenderer,
);
const { device } = renderer;
const game = new Shoothouse(assets);
const buffer = device.createBuffer({
  size: width * height * 4,
  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
const bgra = output.format.startsWith('bgra');
const bytes = Buffer.alloc(width * height * 3);
async function frame(look, pose, clock) {
  if (look.length !== values.length || !look.every(Number.isFinite)) throw Error('Invalid look');
  values.set(look);
  renderer.restart();
  game.reset();
  if (pose === 'hero') {
    game.clock = clock;
    game.update(0, width / height);
    game.frame.set([width, height], 68);
  }
  for (let i = 0; i < frames; i++) {
    if (pose !== 'hero') simulate(game, pose, i - frames + 19, width, height);
    renderer.draw(game.frame, game.transforms);
    if (i % 6 === 5) await device.queue.onSubmittedWorkDone();
  }
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: output }, { buffer, bytesPerRow: width * 4 }, [width, height]);
  device.queue.submit([enc.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const src = new Uint8Array(buffer.getMappedRange());
  const r = bgra ? 2 : 0,
    b = 2 - r;
  for (let i = 0, k = 0; i < src.length; i += 4) {
    bytes[k++] = src[i + r];
    bytes[k++] = src[i + 1];
    bytes[k++] = src[i + b];
  }
  buffer.unmap();
  if (!process.stdout.write(bytes)) await once(process.stdout, 'drain');
}
const rows = createInterface({ input: process.stdin, terminal: false });
for await (const row of rows) {
  const { look, pose = 'hero', clock = 0 } = JSON.parse(row);
  await frame(look, pose, clock);
}
await device.queue.onSubmittedWorkDone();
device.destroy();
process.exit(0);

import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { InteractiveRange } from '../../src/range/gameplay.js';
process.env.RANGE_CLOTH = '1';
const { openRange, assets } = await import('../range-native.mjs');
const [tag = 'response', source = 'src/range/renderer.js', w = '512', length = '120', control = 'full'] =
  process.argv.slice(2);
if (!/^[a-z0-9_-]+$/i.test(tag)) throw Error('Expected a simple run name');
const width = Number(w),
  height = (width * 9) / 16,
  frames = Number(length);
if (width % 64 || width < 64 || !Number.isInteger(frames) || frames < 30) throw Error('Bad capture settings');
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
let capture;
const { renderer, output } = await openRange(
  width,
  height,
  {
    articulated: true,
    ...JSON.parse(process.env.RANGE_OPTIONS ?? '{}'),
    capture(t) {
      capture = t;
    },
  },
  (await import(pathToFileURL(source))).createRangeRenderer,
);
renderer.setBounceMode(control);
const { device } = renderer,
  game = new InteractiveRange(assets);
const pixels = width * height;
const read = device.createBuffer({
  size: 12 * pixels,
  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
const summary = { tag, width, height, frames, control };
function percent(x, p) {
  return x[Math.floor(p * (x.length - 1))];
}
async function sample() {
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: capture[3] }, { buffer: read, bytesPerRow: width * 8 }, [width, height]);
  enc.copyTextureToBuffer({ texture: output }, { buffer: read, offset: pixels * 8, bytesPerRow: width * 4 }, [
    width,
    height,
  ]);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const data = read.getMappedRange();
  const field = new Float16Array(data, 0, pixels * 4);
  const rgba = new Uint8Array(data, pixels * 8, pixels * 4);
  const bgra = output.format.startsWith('bgra');
  const light = new Float32Array(pixels),
    luma = new Float32Array(pixels);
  let total = 0;
  for (let i = 0; i < pixels; i++) {
    const j = 4 * i;
    if (field[j + 3] >= 0) {
      light[i] = 0.2126 * field[j] + 0.7152 * field[j + 1] + 0.0722 * field[j + 2];
      total += light[i];
    }
    luma[i] = 0.2126 * rgba[j + (bgra ? 2 : 0)] + 0.7152 * rgba[j + 1] + 0.0722 * rgba[j + (bgra ? 0 : 2)];
  }
  read.unmap();
  if (!Number.isFinite(total)) throw Error('Invalid light');
  return { light, luma, mean: total / pixels };
}
function rmse(a, b) {
  let err = 0;
  for (let i = 0; i < a.length; i++) {
    const v = a[i] - b[i];
    err += v * v;
  }
  return Math.sqrt(err / a.length);
}
const cuts = [0, 1, 2, 3, 4, 7, 11, 15, 23, 31, 47, 63, 95, 127, 159, 191];
for (const [name, x, y, z, yaw, pitch] of [
  ['rear', 0, 0.4, 1.04, Math.PI, 0.18],
  ['booth', -1.14, 0.35, 2.55, -0.55, 0.28],
  ['hall', 0, 0.38, 1.6, 0, 0.085],
  ['target', -3.35, 0.4, 16.4, -0.1, 0.18],
]) {
  game.reset();
  renderer.restart();
  game.clock = 2;
  game.drawWeapon = false;
  game.eye.set(x, y, z);
  game.pitch = pitch;
  game.yaw = yaw;
  game.update(0, 16 / 9, false);
  game.frame.set([width, height], 68);
  game.frame[71] = 1;
  summary[name] = {};
  const states = { on: [0, 0], blackout: [4095, 0], beam: [4095, 1], beamOff: [4095, 0], restore: [0, 0] };
  for (const [phase, [mask, beam]] of Object.entries(states)) {
    const n = phase.startsWith('beam') ? 18 : frames;
    game.frame[75] = mask;
    game.frame[76] = beam;
    const shots = {};
    const tail = [];
    for (let i = 0; i < n; i++) {
      renderer.draw(game.frame, game.transforms, 0, game);
      if (i >= n - 14 || cuts.includes(i) || phase.startsWith('beam')) {
        const s = await sample();
        if (cuts.includes(i)) shots[i] = s;
        if (i >= n - 14) tail.push(s);
      } else if (i % 10 === 9) await device.queue.onSubmittedWorkDone();
    }
    const field = new Float32Array(pixels),
      rgb = new Float32Array(pixels);
    let mean = 0;
    for (const s of tail) {
      mean += s.mean / tail.length;
      for (let j = 0; j < pixels; j++) {
        field[j] += s.light[j] / tail.length;
        rgb[j] += s.luma[j] / tail.length;
      }
    }
    const sd = new Float32Array(pixels);
    for (const s of tail) for (let j = 0; j < pixels; j++) sd[j] += (s.luma[j] - rgb[j]) ** 2 / tail.length;
    sd.sort();
    const error = Object.fromEntries(
      Object.entries(shots).map(([frame, s]) => [
        frame,
        { mean: s.mean, light: rmse(s.light, field), display: rmse(s.luma, rgb) },
      ]),
    );
    const rms = Math.sqrt(sd.reduce((a, b) => a + b, 0) / pixels);
    summary[name][phase] = { mean, rms, p99: Math.sqrt(percent(sd, 0.99)), error };
    console.log(
      name,
      phase,
      ...[mean, rms, error[0].mean, error[0].display, error[3].display, error[11].display].map((x) =>
        x.toFixed(4),
      ),
    );
  }
  writeFileSync(dir + '/response.json', JSON.stringify(summary, null, 2));
}
process.exit(0);

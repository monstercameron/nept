// Optional native Dawn check. Run npm install --no-save webgpu@0.6.2 first.
import { registerHooks } from 'node:module';
import { readFileSync, writeFileSync } from 'node:fs';
import { create, globals } from 'webgpu';
import * as T from 'three';
import { makeScene, scenes } from '../src/scenes.js';

registerHooks({
  load(url, ctx, next) {
    if (!url.endsWith('.wgsl?raw')) return next(url, ctx);
    return {
      format: 'module',
      shortCircuit: true,
      source: 'export default ' + JSON.stringify(readFileSync(new URL(url), 'utf8')),
    };
  },
});
const { startGPU } = await import('../src/gpu.js');
Object.assign(globalThis, globals);
const gpu = create([]);
Object.defineProperty(navigator, 'gpu', { value: gpu });
const width = Number(process.argv[2] || 640),
  height = (width * 9) / 16;
const id = Number(process.argv[3] || 0);
const scenario = process.argv[4] || 'still';
if (width % 64) throw Error('Use a width divisible by 64');
const config = await makeScene(id);
const camera = new T.PerspectiveCamera(42, width / height, 0.04, 150);
camera.position.fromArray(config.eye);
camera.lookAt(...config.target);
let output;
const canvas = {
  getContext() {
    return {
      configure({ device, format }) {
        output = device.createTexture({
          size: [width, height],
          format,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
      },
      getCurrentTexture() {
        return output;
      },
    };
  },
};
const models = JSON.parse(readFileSync(new URL('../public/models/networks.json', import.meta.url)));
const engine = await startGPU(
  canvas,
  (e) => {
    throw Error(String(e));
  },
  models,
);
const { device } = engine;
engine.load(config.root);
engine.resize(width, height);
console.log(engine.vendor, width, height, id, scenario);
const bytes = width * height * 4;
const read = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
const bgra = gpu.getPreferredCanvasFormat().startsWith('bgra');
async function capture() {
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: output }, { buffer: read, bytesPerRow: width * 4 }, [width, height]);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const rgb = new Uint8Array(read.getMappedRange());
  const y = new Float32Array(width * height);
  for (let i = 0; i < y.length; i++)
    y[i] =
      0.2126 * rgb[4 * i + (bgra ? 2 : 0)] + 0.7152 * rgb[4 * i + 1] + 0.0722 * rgb[4 * i + (bgra ? 0 : 2)];
  read.unmap();
  return y;
}
const result = { scene: id === 0 ? 'Cornell' : scenes[id], motion: scenario, height, mean: [], large: [] };
for (const filter of [0, 1, 2]) {
  engine.reset();
  const opts = { scene: id, mode: 0, layer: 0, pattern: 1, exposure: 0.91, filter };
  let previous,
    delta = 0,
    avg = 0,
    large = 0,
    contrast = 0;
  const timings = [];
  const warmup = 80,
    count = 48;
  for (let k = 0; k < warmup + count; k++) {
    const time = scenario === 'still' ? 0 : k / 60;
    if (scenario === 'orbit') {
      camera.position.fromArray(config.eye);
      camera.position.x += Math.sin(time * 1.7) * 1.1;
      camera.lookAt(...config.target);
    }
    const stats = engine.draw(camera, config, opts, time);
    if (k >= warmup - 1) {
      const frame = await capture();
      if (previous) {
        if (k % 8 === 1) timings.push(stats.gpuMS);
        for (let i = 0; i < frame.length; i++) {
          const d = Math.abs(previous[i] - frame[i]);
          delta += d;
          avg += frame[i];
          large += Number(d > 5);
          if (i % width) contrast += Math.abs(frame[i] - frame[i - 1]);
        }
      }
      previous = frame;
    } else if (k % 4 === 3) await device.queue.onSubmittedWorkDone();
  }
  const n = width * height * count;
  result.mean.push(delta / n);
  result.large.push((100 * large) / n);
  timings.sort((a, b) => a - b);
  console.log({
    filter,
    meanLuma: avg / n,
    meanAbsChange: delta / n,
    over5Percent: (100 * large) / n,
    gradient: contrast / n,
    gpuMedianMs: (timings[2] + timings[3]) / 2,
  });
  if (!(avg / n > 2 && avg / n < 254)) throw Error('Invalid output');
}
await device.queue.onSubmittedWorkDone();
if (process.argv.includes('--save')) {
  const path = new URL('../public/stability.json', import.meta.url);
  const runs = JSON.parse(readFileSync(path, 'utf8'));
  const i = runs.findIndex((r) => r.scene === result.scene && r.motion === scenario && r.height === height);
  runs[i < 0 ? runs.length : i] = result;
  writeFileSync(path, JSON.stringify(runs, null, 2) + '\n');
}
process.exit(0);

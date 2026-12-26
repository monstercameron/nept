// Standalone GPU regression test for the real range mesh and NeDO checkpoint.
// Only this probe reads results back. The game keeps all simulation data on GPU.
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { create, globals } from 'webgpu';
import { Vector3 } from 'three';
import { transportGeometry } from '../../src/range/transport.js';
import { first, count, travel } from '../../src/range/banner-mesh.js';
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
const { createBanners } = await import('../../src/range/banners.js');
Object.assign(globalThis, globals);
const gpu = create([]),
  adapter = await gpu.requestAdapter(),
  device = await adapter.requestDevice();
device.onuncapturederror = (e) => {
  throw Error(e.error.message);
};
const [tag = 'banner', total = '300', iters = '3', rate = '60', relax = '2'] = process.argv.slice(2);
const file = (name) => readFileSync('public/range/' + name);
const assets = {
  data: JSON.parse(file('scene.json')),
  mesh: file('mesh.bin').buffer,
  nedo: file('nedo/nedo-2026-12-08.bin').buffer,
  nedoIterations: +iters,
  relax: +relax,
};
const geometry = transportGeometry(assets);
const orig = new Float32Array(assets.mesh, first * 48, count * 12);
function buffer(bytes, usage) {
  const b = device.createBuffer({
    size: bytes.byteLength ?? bytes,
    usage: usage | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  if (bytes.byteLength) device.queue.writeBuffer(b, 0, bytes);
  return b;
}
const storage = GPUBufferUsage.STORAGE;
const vertices = buffer(new Uint8Array(assets.mesh, 0, assets.data.vertices * 48), storage);
const tris = buffer(geometry.triangles, storage);
const banner = await createBanners(device, assets, geometry.clothJobs, vertices, tris, buffer);
const read = device.createBuffer({
  size: banner.output.size + count * 48 + tris.size,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});
const history = [];
let prev,
  maximum = 0,
  worstStep = 0,
  maxStretch = 0,
  maxError = 0,
  maxSlip = 0;
const point = new Vector3().fromArray(orig, 12 * 231);
const started = performance.now();
for (let step = 0; step < +total; step++) {
  const time = step / +rate;
  if (step === Math.round(+rate * 2)) banner.shoot(point, new Vector3(0, 0, 1), 1);
  if (step === Math.round(+rate * 4)) banner.push(new Vector3(-5, 1, 8), 8, 170);
  const enc = device.createCommandEncoder();
  banner.advance(enc, time);
  const check = step === 0 || step === +total - 1 || step % 20 === 0;
  enc.copyBufferToBuffer(banner.output, 0, read, 0, banner.output.size);
  if (check) {
    enc.copyBufferToBuffer(vertices, first * 48, read, banner.output.size, count * 48);
    enc.copyBufferToBuffer(tris, 0, read, banner.output.size + count * 48, tris.size);
  }
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const data = read.getMappedRange().slice(0, check ? read.size : banner.output.size);
  read.unmap();
  const out = new Float32Array(data, 0, count * 20);
  const mesh = check && new Float32Array(data, banner.output.size, count * 12);
  const faces = check && new Float32Array(data, banner.output.size + count * 48);
  let sum = 0,
    delta = 0,
    peak = 0,
    strain = 0,
    speed = 0,
    err = 0,
    norm = 0;
  if (!out.every(Number.isFinite)) throw Error('Invalid cloth at ' + step);
  for (let i = 0; i < count; i++) {
    const a = i * 20,
      b = i * 12;
    let d = 0,
      change = 0,
      normal = 0;
    for (let k = 0; k < 3; k++) {
      d += (out[a + k] - orig[b + k]) ** 2;
      change += (out[a + k] - out[a + 16 + k]) ** 2;
      normal += out[a + 4 + k] ** 2;
      if (prev) err = Math.max(err, Math.abs(prev[a + k] - out[a + 16 + k]));
      if (check)
        err = Math.max(err, Math.abs(mesh[b + k] - out[a + k]), Math.abs(mesh[b + 4 + k] - out[a + 4 + k]));
    }
    if (check)
      for (const k of [3, 7, 8, 9]) if (orig[b + k] !== mesh[b + k]) throw Error('Corrupt vertex metadata');
    norm = Math.max(norm, Math.abs(normal - 1));
    if (i % 384 < 16) maxSlip = Math.max(maxSlip, Math.sqrt(d));
    peak = Math.max(peak, Math.sqrt(d));
    sum += d;
    delta += change;
    speed = Math.max(speed, Math.sqrt(change));
    for (const j of [1, 16]) {
      if (j === 1 ? i % 16 === 0 : i % 384 < 16) continue;
      let r = 0,
        q = 0;
      for (let k = 0; k < 3; k++) {
        r += (orig[b + k] - orig[b + k - 12 * j]) ** 2;
        q += (out[a + k] - out[a + k - 20 * j]) ** 2;
      }
      strain = Math.max(strain, Math.abs(1 - Math.sqrt(q / r)));
    }
  }
  if (check)
    for (const index of geometry.clothJobs) {
      for (let n = 0; n < 3; n++) {
        const base = index * 12 + n * 4,
          v = faces[base + 3] - first;
        for (let k = 0; k < 3; k++)
          err = Math.max(err, Math.abs(out[v * 20 + k] - faces[base + k] - (n ? faces[index * 12 + k] : 0)));
      }
    }
  maximum = Math.max(maximum, peak);
  maxError = Math.max(maxError, err, norm);
  worstStep = Math.max(worstStep, speed);
  maxStretch = Math.max(maxStretch, strain);
  history.push({
    time,
    rms: Math.sqrt(sum / count),
    peak,
    strain,
    motion: Math.sqrt(delta / count),
    speed,
    err,
    norm,
    z: out[20 * 231 + 2],
  });
  prev = out.slice();
}
const stats = {
  tag,
  rate: +rate,
  frames: +total,
  steps: banner.steps,
  iterations: banner.iterations,
  maximum,
  maxStretch,
  maxSlip,
  worstStep,
  maxError,
  elapsed: (performance.now() - started) / 1000,
};
console.log(stats);
mkdirSync('.research/range-quality/' + tag, { recursive: true });
writeFileSync('.research/range-quality/' + tag + '/cloth.json', JSON.stringify({ stats, history }));
if (!(maxSlip < 0.00001 && maximum <= travel + 0.00001 && maxError < 0.00001 && maximum > 0.005))
  throw Error('Invalid cloth result');
device.destroy();
process.exit(0);

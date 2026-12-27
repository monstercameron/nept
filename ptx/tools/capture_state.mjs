// Record everything the WebGPU renderer sends to and keeps on the GPU:
//   modules/*.wgsl   exact shader text, in creation order
//   layout.json      buffers, textures, pipelines, per-frame pass lists
//   init/            buffer contents before the first draw
//   stream.bin       every queue.writeBuffer call, frame by frame
//   state/F/         every buffer and render target after frame F
// The PTX harness loads state F-1, replays the writes of frame F through the
// PTX kernels and compares with state F. Run from NePT-WebGPU/demo.
import { mkdirSync, writeFileSync, openSync, writeSync, closeSync } from 'node:fs';
import { resolve } from 'node:path';
import { InteractiveRange } from '../../demo/src/range/gameplay.js';
import { createRangePhysics } from '../../demo/src/range/physics.js';
import { RangeTour } from '../../demo/src/range/tour.js';
import { replayEffects } from '../../demo/tools/quality/replay-effects.mjs';

process.env.RANGE_CLOTH = '1';
const { assets, openRange } = await import('../../demo/tools/range-native.mjs');
const out = resolve(process.cwd(), '../ptx/build/cap');
for (const d of ['modules', 'init', 'state']) mkdirSync(resolve(out, d), { recursive: true });
const width = Number(process.env.CAP_W || 1920);
const height = Number(process.env.CAP_H || 1080);
const total = Number(process.env.CAP_FRAMES || 3600);
const states = new Set((process.env.CAP_STATES || '').split(',').filter(Boolean).map(Number));

const layout = { width, height, modules: [], buffers: [], textures: [], pipelines: [], frames: [] };
const bufferIds = new Map();
const pipeIds = new Map();
const live = [];
let frame = -1;
const stream = openSync(resolve(out, 'stream.bin'), 'w');
let cursor = 0;
function emitWrite(id, offset, bytes) {
  const f = layout.frames[frame];
  f.writes.push([id, offset, bytes.length, cursor]);
  writeSync(stream, bytes);
  cursor += bytes.length;
}
function patch(device) {
  const wrap = (obj, name, fn) => {
    const orig = obj[name].bind(obj);
    obj[name] = (...a) => fn(orig, ...a);
  };
  wrap(device, 'createShaderModule', (orig, d) => {
    const m = orig(d);
    const id = layout.modules.length;
    layout.modules.push(d.label ?? '');
    writeFileSync(resolve(out, 'modules', id + '.wgsl'), d.code);
    m.__id = id;
    return m;
  });
  wrap(device, 'createBuffer', (orig, d) => {
    const mappable = d.usage & (GPUBufferUsage.MAP_READ | GPUBufferUsage.MAP_WRITE | GPUBufferUsage.QUERY_RESOLVE);
    const b = orig(mappable ? d : { ...d, usage: d.usage | GPUBufferUsage.COPY_SRC });
    if (!mappable) {
      bufferIds.set(b, layout.buffers.length);
      layout.buffers.push({ size: d.size, usage: d.usage });
      live.push(b);
    }
    return b;
  });
  wrap(device, 'createTexture', (orig, d) => {
    const t = orig({ ...d, usage: d.usage | GPUTextureUsage.COPY_SRC });
    const size = Array.isArray(d.size) ? d.size : [d.size.width, d.size.height];
    layout.textures.push({ size, format: d.format, mips: d.mipLevelCount ?? 1 });
    textures.push(t);
    return t;
  });
  wrap(device.queue, 'writeBuffer', (orig, b, offset, data, start, count) => {
    orig(b, offset, data, ...(start === undefined ? [] : [start]), ...(count === undefined ? [] : [count]));
    const unit = data.BYTES_PER_ELEMENT ?? 1;
    const base = data.byteOffset ?? 0;
    const from = base + (start ?? 0) * unit;
    const len = count === undefined ? data.byteLength - (start ?? 0) * unit : count * unit;
    const bytes = Buffer.from(data.buffer ?? data, from, len);
    const id = bufferIds.get(b);
    if (frame >= 0) emitWrite(id, offset, bytes);
    else {
      init[id] ??= Buffer.alloc(b.size);
      bytes.copy(init[id], offset);
    }
  });
  for (const kind of ['createComputePipelineAsync', 'createRenderPipelineAsync'])
    wrap(device, kind, async (orig, d) => {
      const p = await orig(d);
      const stage = d.compute ?? d.fragment ?? d.vertex;
      pipeIds.set(p, layout.pipelines.length);
      layout.pipelines.push({
        entry: stage.entryPoint ?? 'main',
        module: stage.module.__id,
        constants: stage.constants ?? {},
        kind: d.compute ? 'compute' : 'render',
      });
      return p;
    });
  wrap(device, 'createCommandEncoder', (orig, d) => {
    const enc = orig(d);
    for (const kind of ['beginComputePass', 'beginRenderPass'])
      wrap(enc, kind, (begin, desc) => {
        const pass = begin(desc);
        let current;
        wrap(pass, 'setPipeline', (o, p) => ((current = pipeIds.get(p)), o(p)));
        const log = (o, ...a) => {
          if (frame >= 0) layout.frames[frame].passes.push([layout.pipelines[current].entry, ...a]);
          o(...a);
        };
        if (kind === 'beginComputePass') wrap(pass, 'dispatchWorkgroups', log);
        else for (const k of ['draw', 'drawIndexed']) wrap(pass, k, log);
        return pass;
      });
    return enc;
  });
}
const textures = [];
const init = {};
const gpu = navigator.gpu;
const requestAdapter = gpu.requestAdapter.bind(gpu);
gpu.requestAdapter = async (...a) => {
  const adapter = await requestAdapter(...a);
  const requestDevice = adapter.requestDevice.bind(adapter);
  adapter.requestDevice = async (...b) => {
    const device = await requestDevice(...b);
    patch(device);
    return device;
  };
  return adapter;
};

let seed = 23;
Math.random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
const game = new InteractiveRange(assets);
game.physics = await createRangePhysics(game);
const tour = new RangeTour(game, 23);
const { renderer } = await openRange(width, height, {
  shadowCrossings: true,
  nedoIterations: 2,
  articulated: true,
  motionBlur: true,
  pacer: { unlocked: true },
  traversal: 'direction+first',
});
game.cloth = renderer.cloth;
for (const [id, bytes] of Object.entries(init)) writeFileSync(resolve(out, 'init', id + '.bin'), bytes);
const { device } = renderer;

const pixelBytes = { rgba16float: 8, r32float: 4, bgra8unorm: 4, rgba8unorm: 4, depth24plus: 0, 'rgba8unorm-srgb': 4 };
async function dump(dir) {
  mkdirSync(dir, { recursive: true });
  const chunk = 32 << 20;
  const read = device.createBuffer({ size: chunk, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  async function take(encode, bytes, fd, strip) {
    const enc = device.createCommandEncoder();
    encode(enc);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const px = Buffer.from(new Uint8Array(read.getMappedRange(0, bytes)).slice());
    read.unmap();
    if (!strip) writeSync(fd, px);
    else for (let y = 0; y < strip.rows; y++) writeSync(fd, px, y * strip.pitch, strip.row);
  }
  for (const [b, id] of bufferIds) {
    if (b.size < 4 || deadBuffers.has(id)) continue;
    const fd = openSync(resolve(dir, 'b' + id + '.bin'), 'w');
    for (let at = 0; at < b.size; at += chunk) {
      const n = Math.min(chunk, b.size - at);
      await take((e) => e.copyBufferToBuffer(b, at, read, 0, (n + 3) & ~3), n, fd);
    }
    closeSync(fd);
  }
  for (const [id, t] of textures.entries()) {
    const info = layout.textures[id];
    const px = pixelBytes[info.format];
    if (!px || info.mips > 1) continue; // material maps are rebuilt from the images
    const [w, h] = info.size;
    const row = w * px;
    const pitch = Math.ceil(row / 256) * 256;
    const rows = Math.floor(chunk / pitch);
    const fd = openSync(resolve(dir, 't' + id + '.bin'), 'w');
    for (let y = 0; y < h; y += rows) {
      const n = Math.min(rows, h - y);
      await take(
        (e) =>
          e.copyTextureToBuffer({ texture: t, origin: [0, y] }, { buffer: read, bytesPerRow: pitch, rowsPerImage: n }, [w, n]),
        pitch * n,
        fd,
        { rows: n, pitch, row },
      );
    }
    closeSync(fd);
  }
  read.destroy();
}
// Buffers destroyed by the network checks before the first frame.
const deadBuffers = new Set();
for (const [b, id] of bufferIds) {
  device.pushErrorScope('validation');
  const enc = device.createCommandEncoder();
  const probe = device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  enc.copyBufferToBuffer(b, 0, probe, 0, 4);
  device.queue.submit([enc.finish()]);
  if (await device.popErrorScope()) deadBuffers.add(id);
  probe.destroy();
}
layout.dead = [...deadBuffers];

for (let i = 0; i < total; i++) {
  tour.step(i ? 1 / 60 : 0, 16 / 9);
  game.frame.set([width, height], 68);
  frame = i;
  layout.frames.push({ writes: [], passes: [] });
  renderer.draw(game.frame, game.transforms, 0, replayEffects(game));
  frame = -1;
  if (i % 4 === 3) await device.queue.onSubmittedWorkDone();
  if (states.has(i)) {
    await device.queue.onSubmittedWorkDone();
    await dump(resolve(out, 'state', String(i)));
    console.log('state', i);
  }
}
closeSync(stream);
game.physics.dispose();
writeFileSync(resolve(out, 'layout.json'), JSON.stringify(layout));
console.log(`${total} frames, ${(cursor / 2 ** 20).toFixed(1)} MiB of writes, ${layout.buffers.length} buffers, ${layout.textures.length} textures`);
device.destroy();
process.exit(0);

// Run from the repository root with node demo/tools/quality/smoke-light.mjs.
// Isolate the production gas fragment before blending. Only the background
// irradiance or the power of one local light changes between captures.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { create, globals } from 'webgpu';

const source = (file) => readFileSync(new URL('../../src/range/' + file, import.meta.url), 'utf8');
const shader = source('transients.wgsl');
function section(text, first, next) {
  const start = text.indexOf(first);
  const end = text.indexOf(next, start + first.length);
  assert(start >= 0 && end > start, 'Missing production shader section ' + first);
  return text.slice(start, end);
}

const code = `
${section(shader, 'struct Transient {', '@group(0) @binding(37)')}
${section(source('transport.wgsl'), 'fn random01(', 'fn reciprocal(')}
${section(shader, 'fn plumeNoise(', 'fn flashColor(')}
@group(0) @binding(0) var irradianceMap:texture_2d<f32>;
${section(shader, 'fn smokeLight(', 'fn pressureWarp(')}
@vertex fn triangle(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
  return vec4f(vec2f(f32(i&1u),f32(i>>1u))*4.-1.,0.,1.);
}
@fragment fn probe(@builtin(position) p:vec4f)->@location(0) vec4f {
  let uv=p.xy*2./vec2f(textureDimensions(irradianceMap))-1.;
  if length(uv)>=1. {discard;}
  return driftingGas(effects[1],uv,vec2i(p.xy),100.);
}`;

const side = 64;
const size = [side, side];
const bytes = side * side * 16;
const format = 'rgba32float';
const gpu = create([]);
const adapter = await gpu.requestAdapter();
assert(adapter, 'WebGPU adapter required');
const device = await adapter.requestDevice();
const { GPUTextureUsage: T, GPUBufferUsage: B, GPUMapMode } = globals;

async function measure() {
  const module = device.createShaderModule({ code });
  const pipeline = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: { module, entryPoint: 'triangle' },
    fragment: { module, entryPoint: 'probe', targets: [{ format }] },
  });
  const incident = device.createTexture({
    size,
    format: 'rgba8unorm',
    usage: T.TEXTURE_BINDING | T.COPY_DST,
  });
  const target = device.createTexture({ size, format, usage: T.RENDER_ATTACHMENT | T.COPY_SRC });
  const read = device.createBuffer({ size: bytes, usage: B.MAP_READ | B.COPY_DST });
  const effects = device.createBuffer({ size: 128, usage: B.STORAGE | B.COPY_DST });
  const bindings = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: incident.createView() },
      { binding: 36, resource: { buffer: effects } },
    ],
  });
  async function capture(rgb, power) {
    const texture = new Uint8Array(side * side * 4);
    for (let i = 0; i < texture.length; i += 4) texture.set(rgb, i);
    device.queue.writeTexture({ texture: incident }, texture, { bytesPerRow: side * 4 }, size);
    const records = new Float32Array(32);
    records.set([0, 1, 2, 4.9]);
    records.set([9.3 * power, 4.14 * power, 1.32 * power], 8);
    records[15] = 1;
    records.set([0, 1, 3, 0.14, 0, 0, 0, 3, 0.23, 0.21, 0.19, 0.25, 44.31, 0.8], 16);
    device.queue.writeBuffer(effects, 0, records);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        { view: target.createView(), loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindings);
    pass.draw(3);
    pass.end();
    encoder.copyTextureToBuffer({ texture: target }, { buffer: read, bytesPerRow: side * 16 }, size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(read.getMappedRange().slice(0));
    read.unmap();
    assert(result.every(Number.isFinite), 'Nonfinite fragment');
    return result;
  }

  const red = await capture([255, 0, 0], 0);
  const blue = await capture([0, 0, 255], 0);
  const lit = await capture([255, 0, 0], 0.25);
  let pixels = 0;
  let background = 0;
  let transient = 0;
  for (let i = 0; i < red.length; i += 4) {
    assert.equal(red[i + 3], blue[i + 3], 'Background changed opacity');
    assert.equal(red[i + 3], lit[i + 3], 'Light changed opacity');
    if (red[i + 3] <= 0) continue;
    pixels++;
    for (let k = i; k < i + 3; k++) {
      background += (red[k] - blue[k]) ** 2;
      transient += (red[k] - lit[k]) ** 2;
    }
  }
  assert(pixels > 64, 'Smoke did not cover enough pixels');
  const rms = (sum) => Math.sqrt(sum / (3 * pixels));
  const result = { pixels, backgroundRms: rms(background), lightRms: rms(transient) };
  console.log(JSON.stringify(result));
  assert(result.lightRms > 1e-5, 'Smoke ignored a nearby flash');
  if (process.argv.includes('--strict')) assert(result.backgroundRms < 1e-6, 'Background tinted smoke');
}

try {
  await measure();
} finally {
  device.destroy();
}

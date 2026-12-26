// Run from the repository root with node demo/tools/quality/smoke-light.mjs.
// Isolate production particle lighting before blending. Replace the hall BVH
// with a visibility switch and feed the pulse filter a known depth map.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { create, globals } from 'webgpu';

const source = (file) => readFileSync(new URL('../../src/range/' + file, import.meta.url), 'utf8');
const shader = source('transients.wgsl');
const transport = source('transport.wgsl');
function section(text, first, next) {
  const start = text.indexOf(first);
  const end = text.indexOf(next, start + first.length);
  assert(start >= 0 && end > start, 'Missing production shader section ' + first);
  return text.slice(start, end);
}

const code = `
${section(shader, 'struct Transient {', '@group(0) @binding(37)')}
${section(transport, 'fn random01(', 'fn reciprocal(')}
${section(shader, 'fn pulseRadius(', 'fn pulseShading(')}
@group(0) @binding(0) var irradianceMap:texture_2d<f32>;
struct Frame {
  anim:vec4f, beamOrigin:vec4f, camera:mat4x4f, eye:vec4f,
  vp:mat4x4f, lens:mat4x4f, size:vec4f,
}
struct ObjectState {m:mat4x4f}
struct Point {p:vec4f}
var<private> objects:array<ObjectState,1>;
var<private> mesh:array<Point,1>;
@group(0) @binding(1) var<uniform> f:Frame;
@group(0) @binding(38) var impulseRead:texture_2d<f32>;
${section(source('range.wgsl'), 'fn foldOct(', 'fn unpackNormal(')}
${section(shader, 'fn pulseVisibility(', '// The hands')}
${section(source('lighting.wgsl'), 'const stripPower=', 'const practicalPower=')}
${section(source('reflections.wgsl'), 'const stripRows=', 'fn stripRow(')}
${section(transport, 'const practicalTint=', 'fn lighting(')}
struct Hit { ids:vec3u }
fn rangeHit(p:vec3f,l:vec3f,d:f32,shadow:bool)->Hit {return Hit(vec3u(u32(f.anim.x)));}
fn practicalAt(p:vec3f,n:vec3f,air:bool)->vec4f{return vec4f(0);}
fn beamEnergy(p:vec3f,n:vec3f)->vec3f{return vec3f(0);}
${section(transport, 'fn lightSample(', '// Only the modeled')}
${section(transport, 'fn tubeTint(', 'fn illuminate(')}
${section(shader, 'struct EffectVertex {', 'fn pressureWarp(')}
@fragment fn probe(v:EffectVertex)->@location(0) vec4f {
  let p=v.clip;
  if all(p.xy<vec2f(1)){return textureLoad(irradianceMap,vec2i(0),0);}
  let uv=p.xy*2./vec2f(textureDimensions(irradianceMap))-1.;
  let item=effects[v.index];
  if item.velocity.w==8.||item.velocity.w==9.{return smallBody(item,uv,100.,v.incident,v.normal);}
  if length(uv)>=1. {discard;}
  if item.velocity.w==4.{return chipColor(item,item.tint.w,length(uv),1.,v.incident);}
  return driftingGas(item,uv,v.incident,100.);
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
    vertex: { module, entryPoint: 'effectQuad' },
    primitive: { topology: 'triangle-strip' },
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
  const frame = device.createBuffer({ size: 64 * 4, usage: B.UNIFORM | B.COPY_DST });
  const depth = device.createTexture({ size, format: 'r32float', usage: T.TEXTURE_BINDING | T.COPY_DST });
  const bindings = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: incident.createView() },
      { binding: 1, resource: { buffer: frame } },
      { binding: 36, resource: { buffer: effects } },
      { binding: 38, resource: depth.createView() },
    ],
  });
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const params = new Float32Array(64);
  params.set(identity, 8);
  params.set([0, 1, 0, 1], 24);
  params.set(identity, 28);
  params[41] = -1; // center the particle at y = 1
  params[44] = params[49] = 24; // overfill the target, even for rotated chips
  params.set([side, side], 60);
  async function capture(kind, rgb, power, off = 4095, blocked = false, x = 0) {
    params[0] = Number(blocked);
    params[3] = off;
    device.queue.writeBuffer(frame, 0, params);
    device.queue.writeTexture(
      { texture: depth },
      new Float32Array(side * side).fill(blocked ? 0.2 : 5),
      { bytesPerRow: side * 4 },
      size,
    );
    const texture = new Uint8Array(side * side * 4);
    for (let i = 0; i < texture.length; i += 4) texture.set(rgb, i);
    device.queue.writeTexture({ texture: incident }, texture, { bytesPerRow: side * 4 }, size);
    const records = new Float32Array(32);
    records.set([x, 1, 2, 4.9]);
    records.set([9.3 * power, 4.14 * power, 1.32 * power], 8);
    records[15] = 1;
    records.set([0, 1, 3, 0.14, 0, 0, 1, kind, 0.23, 0.21, 0.19, 0.25, 44.31, 0.8], 16);
    device.queue.writeBuffer(effects, 0, records);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        { view: target.createView(), loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindings);
    pass.draw(4, 1, 0, 1);
    pass.end();
    encoder.copyTextureToBuffer({ texture: target }, { buffer: read, bytesPerRow: side * 16 }, size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(read.getMappedRange().slice(0));
    read.unmap();
    assert(result.every(Number.isFinite), 'Nonfinite fragment');
    assert.deepEqual(
      [...result.slice(0, 3)],
      rgb.map((x) => x / 255),
      'Background did not reach the draw',
    );
    return result;
  }

  for (const kind of [3, 4, 8, 9]) {
    const red = await capture(kind, [255, 0, 0], 0);
    const blue = await capture(kind, [0, 0, 255], 0);
    const lit = await capture(kind, [255, 0, 0], 0.25);
    const tube = await capture(kind, [255, 0, 0], 0, 4091);
    const blocked = await capture(kind, [255, 0, 0], 0.25, 4091, true);
    let pixels = 0;
    let background = 0;
    let transient = 0;
    let fixture = 0;
    for (let i = 0; i < red.length; i += 4) {
      assert.equal(red[i + 3], blue[i + 3], 'Background changed opacity');
      assert.equal(red[i + 3], lit[i + 3], 'Light changed opacity');
      assert.equal(red[i + 3], tube[i + 3]);
      assert.equal(red[i + 3], blocked[i + 3]);
      if (red[i + 3] <= 0) continue;
      pixels++;
      for (let k = i; k < i + 3; k++) {
        assert.equal(red[k], 0, 'Unlit particle emitted light');
        assert.equal(blocked[k], 0, 'Occluded sources lit particle');
        background += (red[k] - blue[k]) ** 2;
        transient += (red[k] - lit[k]) ** 2;
        fixture += (red[k] - tube[k]) ** 2;
      }
    }
    assert(pixels > 64, 'Particle did not cover enough pixels');
    const rms = (sum) => Math.sqrt(sum / (3 * pixels));
    const result = {
      kind,
      pixels,
      backgroundRms: rms(background),
      lightRms: rms(transient),
      tubeRms: rms(fixture),
    };
    if (kind === 8 || kind === 9) {
      const radius = kind === 8 ? 0.32 : 0.53;
      const disk = Math.PI * ((side * radius) / 2) ** 2;
      assert(Math.abs(pixels - disk) < 0.06 * disk, 'End-on body did not project to a disk');
      const centerOfLight = (rgba) => {
        let mass = 0,
          weighted = 0;
        for (let i = 4; i < rgba.length; i += 4) {
          const x = ((i / 4) % side) + 0.5 - side / 2;
          mass += rgba[i];
          weighted += rgba[i] * x;
        }
        return weighted / mass;
      };
      result.left = centerOfLight(await capture(kind, [255, 0, 0], 0.25, 4095, false, -1));
      result.right = centerOfLight(await capture(kind, [255, 0, 0], 0.25, 4095, false, 1));
      assert(result.left < -1 && result.right > 1, 'Highlight did not follow the emitter');
    }
    console.log(JSON.stringify(result));
    assert(result.lightRms > 1e-5, 'Particle ignored a nearby flash');
    assert(result.tubeRms > 1e-5, 'Particle ignored a live ceiling circuit');
    if (process.argv.includes('--strict')) assert(result.backgroundRms < 1e-6, 'Background tinted particle');
  }
}

try {
  await measure();
} finally {
  device.destroy();
}

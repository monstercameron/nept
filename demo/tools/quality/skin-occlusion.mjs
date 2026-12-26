// Precompute short-range visibility in the skinned mesh. This bakes no
// room illumination, pose-dependent screen image, texture or camera motion.
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { create, globals } from 'webgpu';
import { buildTree } from '../../src/mesh.js';

const [tag = 'skin', rays = '256', selection = 'used'] = process.argv.slice(2);
const samples = Number(rays);
if (!Number.isInteger(samples) || samples < 16 || samples > 2048)
  throw Error('Expected 16-2048 rays per vertex');
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
const source = (name) => readFileSync('public/range/' + name);
const model = JSON.parse(source('scene.json'));
const mesh = source('mesh.bin'),
  poses = source('poses.bin');
const matrices = new Float32Array(poses.buffer, poses.byteOffset, poses.byteLength / 4);
const { first, count } = model.groups[0];
const faces = new Uint32Array(mesh.buffer, mesh.byteOffset + 48 * model.vertices + first * 4, count);
const vertexCount = 1 + faces.reduce((a, b) => Math.max(a, b));
const frames = matrices.length / (model.joints * 12);
const attribs = new Float32Array(mesh.buffer, mesh.byteOffset, vertexCount * 12);
const positions = new Float32Array(vertexCount * 16);
const weights = new Uint8Array(mesh.buffer, mesh.byteOffset, vertexCount * 48);
const used = [0, 3, 4, 6, 8, 9].flatMap((clip) => {
  const [start, n] = model.clips[clip];
  return Array.from({ length: n }, (_, i) => start + i);
});
const list =
  selection === 'used'
    ? used
    : selection === 'all'
      ? Array.from({ length: frames }, (_, i) => i)
      : selection.split(',').map(Number);
if (list.some((i) => !Number.isInteger(i) || i < 0 || i >= frames)) throw Error('Bad frame');
const settings = JSON.stringify({ samples, frames, vertexCount, used });
const meta = dir + '/skin.json';
if (existsSync(meta) && readFileSync(meta, 'utf8') !== settings)
  throw Error('Incompatible transfer settings');
writeFileSync(meta, settings);

function deform(frame) {
  for (let i = 0; i < vertexCount; i++) {
    const x = i * 12,
      w = i * 48 + 40,
      d = i * 16;
    const a = attribs[x],
      b = attribs[x + 1],
      c = attribs[x + 2];
    const nx = attribs[x + 4],
      ny = attribs[x + 5],
      nz = attribs[x + 6];
    if (attribs[x + 3] !== 0) throw Error('Viewmodel vertices should be contiguous');
    for (let k = 0; k < 3; k++) {
      let p = 0,
        n = 0;
      for (let j = 0; j < 4; j++) {
        const weight = weights[w + 4 + j] / 255;
        if (!weight) continue;
        const t = (frame * model.joints + weights[w + j]) * 12 + k * 4;
        const r = matrices[t],
          s = matrices[t + 1],
          u = matrices[t + 2];
        p += weight * (a * r + b * s + c * u + matrices[t + 3]);
        // The exported first-person clip includes a reflection. The
        // transformed outward winding is opposite the original normal.
        n -= weight * (nx * r + ny * s + nz * u);
      }
      positions[d + k] = p;
      positions[d + 4 + k] = n;
    }
    const norm = Math.hypot(positions[d + 4], positions[d + 5], positions[d + 6]);
    if (norm > 1e-8) for (let k = 4; k <= 6; k++) positions[d + k] /= norm;
  }
  const items = [];
  for (let i = 0; i < count; i += 3) {
    const a = faces[i],
      b = faces[i + 1],
      c = faces[i + 2];
    const tri = [a, b, c, 0];
    for (let k = 0; k < 3; k++)
      tri.push((positions[a * 16 + k] + positions[b * 16 + k] + positions[c * 16 + k]) / 3);
    items.push(tri);
  }
  return buildTree(positions, [items]);
}

Object.assign(globalThis, globals);
const gpu = create([]);
const device = await (await gpu.requestAdapter({ powerPreference: 'high-performance' })).requestDevice();
device.onuncapturederror = (e) => {
  throw Error(e.error.message);
};
const module = device.createShaderModule({ code: readFileSync('tools/quality/skin-occlusion.wgsl', 'utf8') });
const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
if (errors.length) throw Error(errors.map((m) => m.lineNum + ' ' + m.message).join('\n'));
const pipe = await device.createComputePipelineAsync({
  layout: 'auto',
  compute: { module, entryPoint: 'integrate', constants: { samples } },
});
const size = vertexCount * 4;
const output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
const read = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const start = performance.now();
let made = 0;
for (const frame of list) {
  const target = dir + '/' + frame + '.rgba';
  if (existsSync(target) && readFileSync(target).length === size) continue;
  const { nodes, tris } = deform(frame);
  const inputs = [positions, nodes, tris].map((bytes) => {
    const buffer = device.createBuffer({
      size: bytes.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buffer, 0, bytes);
    return buffer;
  });
  const group = device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: [...inputs, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  const enc = device.createCommandEncoder(),
    pass = enc.beginComputePass();
  pass.setPipeline(pipe);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(Math.ceil(vertexCount / 64));
  pass.end();
  enc.copyBufferToBuffer(output, 0, read, 0, size);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const bytes = new Uint8Array(read.getMappedRange());
  if (!bytes.some((v, k) => k % 4 === 3 && v > 192) || !bytes.some((v, k) => k % 4 === 3 && v < 128))
    throw Error('Missing both exposed and occluded vertices');
  writeFileSync(target, bytes);
  read.unmap();
  for (const b of inputs) b.destroy();
  if (++made % 10 === 1 || list.length < 10)
    console.log('pose', frame, 'seconds', ((performance.now() - start) / 1000).toFixed(2));
}
console.log('Wrote', made, 'frames with', samples, 'rays at', vertexCount, 'vertices');
device.destroy();
process.exit(0);

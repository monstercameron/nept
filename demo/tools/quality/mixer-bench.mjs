// Time only the mixer passes on the real tables. This is not a frame time.
//   node tools/quality/mixer-bench.mjs TAG
import { create, globals } from 'webgpu';
import { readFileSync, writeFileSync } from 'node:fs';
import { freemem } from 'node:os';

if (freemem() < 4 * 2 ** 30) throw Error('Under 4 GB of memory is free. Not starting.');
Object.assign(globalThis, globals);
const root = '.research/range-quality/' + process.argv[2];
const affine = readFileSync(root + '/affine.bin'),
  round = readFileSync(root + '/round.bin');
const n = round.length / 52;
// Hold the instance. Collecting it while the device is alive crashes Dawn.
globalThis.nativeGpu = create([]);
const adapter = await nativeGpu.requestAdapter({ powerPreference: 'high-performance' });
const device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
device.onuncapturederror = (e) => {
  throw Error(e.error.message);
};
const module = device.createShaderModule({
  code: `
struct Args {power:array<vec4f,3>, count:u32, a:u32, b:u32, level:f32}
@group(0) @binding(0) var<uniform> u:Args;
@group(0) @binding(1) var<storage,read> table:array<vec2u>;
@group(0) @binding(2) var<storage,read> states:array<u32>;
@group(0) @binding(3) var<storage,read_write> result:array<vec4f>;
fn half3(h:vec2u)->vec3f{return vec3f(unpack2x16float(h.x),unpack2x16float(h.y).x);}
fn shared3(v:u32)->vec3f{
  return vec3f(vec3u(v,v>>9u,v>>18u)&vec3u(511))*exp2(f32(v>>27u)-24.);
}
// Constant lamp field plus twelve weighted circuits.
@compute @workgroup_size(64) fn affine(@builtin(global_invocation_id) id:vec3u){
  let i=id.x; if i>=u.count {return;}
  var y=half3(table[i*13u]);
  for(var k=0u;k<12u;k++){y+=u.power[k>>2u][k&3u]*half3(table[i*13u+k+1u]);}
  result[i]=vec4f(max(y,vec3f(0)),0.);
}
// Fade between the current state of the round and the next one.
@compute @workgroup_size(64) fn fade(@builtin(global_invocation_id) id:vec3u){
  let i=id.x; if i>=u.count {return;}
  result[i]=vec4f(mix(shared3(states[u.b*u.count+i]),shared3(states[u.a*u.count+i]),u.level),0.);
}`,
});
const upload = (data, usage) => {
  const b = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(b, 0, data);
  return b;
};
const powers = Array.from({ length: 12 }, (_, i) => (i % 3 ? 1 : 0.25));
const args = new ArrayBuffer(64);
new Float32Array(args).set(powers);
new Uint32Array(args, 48).set([n, 3, 4]);
new Float32Array(args)[15] = 0.375;
const uniform = upload(args, GPUBufferUsage.UNIFORM);
const inputs = {
  affine: [1, upload(affine, GPUBufferUsage.STORAGE)],
  fade: [2, upload(round, GPUBufferUsage.STORAGE)],
};
const size = n * 16;
const result = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
// Timestamps tick in 65.5 microsecond steps here, so one reading is coarse.
// Report the mean of many single dispatches. Batching dispatches in a pass
// gave rates above plausible memory bandwidth, so do not use that.
const reps = 2000;
const querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
const stamps = device.createBuffer({
  size: 256 * reps,
  usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
});
const times = device.createBuffer({
  size: 256 * reps,
  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
const passes = {};
for (const [name, [binding, buffer]] of Object.entries(inputs)) {
  const pipeline = await device.createComputePipelineAsync({
    layout: 'auto',
    compute: { module, entryPoint: name },
  });
  const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniform } },
      { binding, resource: { buffer } },
      { binding: 3, resource: { buffer: result } },
    ],
  });
  passes[name] = (enc, timed) => {
    const p = enc.beginComputePass(
      timed
        ? { timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } }
        : undefined,
    );
    p.setPipeline(pipeline);
    p.setBindGroup(0, group);
    p.dispatchWorkgroups(Math.ceil(n / 64));
    p.end();
  };
}
// Check the GPU output against a CPU evaluation of the same packed tables.
const half = new Float16Array(affine.buffer.slice(affine.byteOffset, affine.byteOffset + affine.length));
const words = new Uint32Array(round.buffer.slice(round.byteOffset, round.byteOffset + round.length));
const expect = {
  affine(i, c) {
    let y = half[i * 52 + c];
    for (let k = 0; k < 12; k++) y += powers[k] * half[i * 52 + (k + 1) * 4 + c];
    return Math.max(0, y);
  },
  fade(i, c) {
    const at = (s) => ((words[s * n + i] >>> (9 * c)) & 511) * 2 ** ((words[s * n + i] >>> 27) - 24);
    return 0.375 * at(3) + 0.625 * at(4);
  },
};
const report = {
  vertices: n,
  passes_timed: reps,
  timestamp_step_ms: 0.065536,
  adapter: adapter.info?.description,
  passes: {},
};
for (const name of Object.keys(passes)) {
  const enc = device.createCommandEncoder();
  passes[name](enc);
  enc.copyBufferToBuffer(result, 0, read, 0, size);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const got = new Float32Array(read.getMappedRange());
  let worst = 0;
  for (let i = 0; i < n; i++)
    for (let c = 0; c < 3; c++) worst = Math.max(worst, Math.abs(got[i * 4 + c] - expect[name](i, c)));
  read.unmap();
  if (!(worst < 1e-4)) throw Error(name + ' disagrees with the CPU by ' + worst);
  report.passes[name] = { max_cpu_difference: worst };
}
// Alternate the passes so clock changes affect both alike.
for (let i = 0; i < reps; i++) {
  const enc = device.createCommandEncoder();
  passes[i % 2 ? 'fade' : 'affine'](enc, true);
  enc.resolveQuerySet(querySet, 0, 2, stamps, 256 * i);
  device.queue.submit([enc.finish()]);
  if (i % 8 === 7) await device.queue.onSubmittedWorkDone();
}
const enc = device.createCommandEncoder();
enc.copyBufferToBuffer(stamps, 0, times, 0, times.size);
device.queue.submit([enc.finish()]);
await times.mapAsync(GPUMapMode.READ);
const t = new BigUint64Array(times.getMappedRange());
for (const [j, name] of Object.keys(passes).entries()) {
  const ms = [];
  for (let i = 40 + j; i < reps; i += 2) ms.push(Number(t[i * 32 + 1] - t[i * 32]) / 1e6);
  ms.sort((a, b) => a - b);
  Object.assign(report.passes[name], {
    mean_ms: ms.reduce((a, b) => a + b, 0) / ms.length,
    median_ms: ms[ms.length >> 1],
    p95_ms: ms[Math.floor(ms.length * 0.95)],
    table_bytes: inputs[name][1].size,
  });
}
writeFileSync(root + '/bench.json', JSON.stringify(report, null, 2));
console.log(report);
process.exit(0);

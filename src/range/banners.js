import kernels from './nedo.wgsl?raw';
import update from './banner-update.wgsl?raw';
import { bannerMesh, first, count, travel } from './banner-mesh.js';

const dt = 1 / 60;
const groups = Math.ceil(count / 64);
const solve = [
  ['cs_energy_and_reduce', groups],
  ['cs_nedo_gradient_scale', 1],
  ['cs_nedo_encode', Math.ceil(count / 4)],
  ['cs_nedo_graph_update', Math.ceil(count / 4)],
  ['cs_nedo_scale_and_apply', Math.ceil(count / 96)],
];

export function bannerWeights(bytes) {
  const header = new Uint32Array(bytes, 0, 8);
  if (
    bytes.byteLength !== 229312 ||
    header[0] !== 0x4f44454e ||
    header[1] !== 2 ||
    header[2] !== 96 ||
    header[3] !== 1 ||
    header[6] !== 57320
  )
    throw Error('Expected packed NeDO v2 checkpoint');
  return new Uint32Array(bytes, 32);
}

export const bannerMotion = `
@group(0) @binding(33) var<storage,read> bannerHistory:array<vec4f>;
fn previousPoint(i:u32,p:vec3f)->vec3f {
  if i>=${first}u&&i<${first + count}u {return bannerHistory[(i-${first}u)*5u+4u].xyz;}
  return p;
}`;

export async function createBanners(device, assets, jobs, vertices, triangles, buffer) {
  const { state, constants, topology, geometry } = bannerMesh(assets);
  const storage = GPUBufferUsage.STORAGE;
  const mesh = [topology, geometry, bannerWeights(assets.nedo)].map((a) => buffer(a, storage));
  const params = new Float32Array(2624 / 4),
    words = new Uint32Array(params.buffer);
  words.set(constants);
  params.set(
    [
      dt,
      9.81,
      Math.exp(-3.5 * dt),
      -1.25,
      0.01,
      420,
      0.65,
      0.018 * dt,
      0.4,
      0.04,
      -0.74,
      0,
      1.1,
      0.008,
      -5.4,
      -14,
      0,
      0,
      -1,
      travel,
      1,
      1,
      1,
      1.85,
    ],
    20,
  );
  const aux = new Float32Array(8 + 3 * 256);
  aux.fill(-7.6, 0, 6);
  const stateBuffer = buffer(state, storage),
    auxBuffer = buffer(aux, storage);
  const output = buffer(count * 80, storage | GPUBufferUsage.COPY_SRC);
  const writable = [stateBuffer, buffer(count * 96 * 4, storage), auxBuffer, buffer(96 * 4, storage), output];
  function bindings(types) {
    return device.createBindGroupLayout({
      entries: types.map((type, binding) => ({
        binding,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type },
      })),
    });
  }
  function bind(layout, buffers) {
    return device.createBindGroup({
      layout,
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }
  const fixed = bindings(['uniform', ...mesh.map(() => 'read-only-storage')]);
  const dynamic = bindings(writable.map(() => 'storage'));
  const resources = bind(dynamic, writable);
  const layout = device.createPipelineLayout({ bindGroupLayouts: [fixed, dynamic] });
  const module = device.createShaderModule({ code: kernels, label: 'DungeonFlux NeDO · hanging fabric' });
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
  if (errors.length) throw Error(errors.map((e) => e.lineNum + ' ' + e.message).join('\n'));
  const pipes = {};
  const stages = [
    ['cs_predict', groups],
    ...solve,
    ['cs_red', Math.ceil(count / 128)],
    ['cs_black', Math.ceil(count / 128)],
    ['cs_advance', groups],
    ['cs_finalize_normals', groups],
  ];
  await Promise.all(
    stages.map(async ([entryPoint]) => {
      pipes[entryPoint] = await device.createComputePipelineAsync({
        layout,
        compute: { module, entryPoint },
      });
    }),
  );
  const publish = await device.createComputePipelineAsync({
    layout: 'auto',
    compute: {
      module: device.createShaderModule({ code: update }),
      entryPoint: 'publish',
      constants: { first },
    },
  });
  const targets = bind(publish.getBindGroupLayout(0), [output, buffer(jobs, storage), vertices, triangles]);
  // Separate uniforms for each catch-up dispatch. Writes to a shared buffer
  // would otherwise expose only the last substep's pressure and wind time.
  const slots = Array.from({ length: 4 }, () => {
    const uniform = buffer(params.byteLength, GPUBufferUsage.UNIFORM);
    return { uniform, group: bind(fixed, [uniform, ...mesh]) };
  });
  // Keep one asynchronous read outstanding at most. A busy GPU can
  // skip a snapshot without blocking input or waiting for a fence.
  let receive,
    staging,
    epoch = 0;
  function track(callback) {
    receive = callback;
    staging ??= device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }
  function snapshot(enc) {
    if (!receive || staging.mapState !== 'unmapped') return;
    const lap = epoch;
    enc.copyBufferToBuffer(output, 0, staging, 0, output.size);
    return async () => {
      try {
        await staging.mapAsync(GPUMapMode.READ);
        if (lap === epoch) receive(new Float32Array(staging.getMappedRange()));
      } finally {
        staging.unmap();
      }
    };
  }
  const impacts = [];
  let last = null,
    phase = 0,
    steps = 0,
    age = 0;
  const iterations = assets.nedoIterations ?? 2;
  function reset() {
    epoch++;
    last = null;
    phase = 0;
    steps = 0;
    age = 0;
    impacts.length = 0;
    device.queue.writeBuffer(stateBuffer, 0, state);
    device.queue.writeBuffer(auxBuffer, 0, aux);
    device.queue.writeBuffer(output, 0, new Uint8Array(output.size));
  }
  function pressure(p, r, strength, dir, inner = 0, outer = r) {
    if (!(r > 0 && strength > 0)) return;
    if (impacts.length >= 20) impacts.shift();
    impacts.push([
      p.x,
      p.y,
      p.z,
      r,
      dir?.x ?? 0,
      dir?.y ?? 0,
      dir?.z ?? 0,
      strength,
      Number(!!dir),
      inner,
      outer,
    ]);
  }
  function advance(enc, time, timestamps) {
    if (last !== null && time < last) reset();
    phase += last === null ? 1 : Math.min((time - last) / dt, 3);
    last = time;
    const n = Math.min(3, Math.floor(phase + 1e-5));
    phase = Math.max(0, phase - n);
    const pass = enc.beginComputePass({ label: 'NeDO fabric', timestampWrites: timestamps });
    pass.setBindGroup(1, resources);
    function dispatch(name, workgroups) {
      pass.setPipeline(pipes[name]);
      pass.dispatchWorkgroups(workgroups);
    }
    for (let s = 0; s <= n; s++) {
      // Hits belong to this frame. Do not backdate them into earlier
      // catch-up ticks or consume them on an interpolation-only frame.
      words[18] = s === n - 1 ? impacts.length : 0;
      params[31] = age;
      params[364] = phase;
      for (let k = 0; k < words[18]; k++) params.set(impacts[k], 44 + 16 * k);
      device.queue.writeBuffer(slots[s].uniform, 0, params, 0, Math.max(365, 44 + words[18] * 16));
      pass.setBindGroup(0, slots[s].group);
      if (s === n) break;
      dispatch('cs_predict', groups);
      for (let i = 0; i < iterations; i++) for (const [key, num] of solve) dispatch(key, num);
      for (let i = 0; i < (assets.relax ?? 5); i++) {
        dispatch('cs_red', Math.ceil(count / 128));
        dispatch('cs_black', Math.ceil(count / 128));
      }
      dispatch('cs_advance', groups);
      if (s === n - 1) impacts.length = 0;
      age += dt;
      steps++;
    }
    dispatch('cs_finalize_normals', groups);
    pass.setPipeline(publish);
    pass.setBindGroup(0, targets);
    pass.dispatchWorkgroups(Math.ceil(Math.max(count, jobs.length) / 64));
    pass.end();
  }
  return {
    advance,
    reset,
    snapshot,
    track,
    output,
    iterations,
    get steps() {
      return steps;
    },
    shoot: (p, dir, power) => pressure(p, 0.44, 162 * power, dir),
    push: (p, reach, power, inner, outer) =>
      pressure(p, reach, Math.min(195, power * 1.1), null, inner, outer),
  };
}

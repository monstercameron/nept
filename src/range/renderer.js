import { addFlashlight, flashlightPose } from './flashlight.js';
import beamShader from './flashlight.wgsl?raw';
import { bannerMotion, createBanners } from './banners.js';
import { gatherSchedule } from './schedule.js';
import resolveShader from './resolve.wgsl?raw';
import deployedReflection from './reflection.json' with { type: 'json' };
import deployedResolve from './resolve.json' with { type: 'json' };
import lighting from './lighting.wgsl?raw';
import { refinePlanes } from './patches.js';
import stabilization from './stabilize.wgsl?raw';
import shader from './range.wgsl?raw';
import reflections from './reflections.wgsl?raw';
import transport from './transport.wgsl?raw';
import { transportGeometry } from './transport.js';
import { emit, validate } from '../network.js';
import deployedShadow from './shadow-fast.json' with { type: 'json' };

const analyticShadow = `
fn shadowNet(a:vec4f,b:vec4f,unused:vec4f)->vec2f{
  return vec2f(0.,.8-.55*smoothstep(.35,.95,b.w));
}`;
const noProbe = 'fn recordShadow(q:vec2i,p:vec3f,n:vec3f,a:vec4f,b:vec4f,s:f32)->f32{return s;}';

function shadowShader(model) {
  if (!model) return analyticShadow;
  if (!model.recurrent) return emit('shadowNet', model);
  // Match the polarity-invariant inputs and bounded history used in training.
  return (
    emit('shadowGates', model) +
    `
  fn shadowNet(a:vec4f,b:vec4f,unused:vec4f)->vec2f{
    let x=vec4f(abs(a.xyz-.5)*2.,a.w*min(1.,f32(f.gi.x)*.125));
    return shadowGates(x,b,unused)*vec2f(1.,.94);
  }`
  );
}

export async function loadRange() {
  async function file(path, kind = 'arrayBuffer') {
    const res = await fetch('./range/' + path);
    if (!res.ok) throw Error('Could not load ' + path);
    return res[kind]();
  }
  const [data, mesh, poses, nedo, ...images] = await Promise.all([
    file('scene.json', 'json'),
    file('mesh.bin'),
    file('poses.bin'),
    file('nedo/nedo-2026-12-08.bin'),
    ...['color', 'orm', 'normal'].map(async (key) =>
      createImageBitmap(await file(key + '.jpg', 'blob'), { colorSpaceConversion: 'none' }),
    ),
  ]);
  return { data, mesh, poses, images, nedo };
}

export async function createRangeRenderer(canvas, assets, fail) {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw Error('Shoothouse needs WebGPU. Enable graphics acceleration and reload.');
  const device = await adapter.requestDevice({ requiredFeatures: assets.profile ? ['timestamp-query'] : [] });
  device.onuncapturederror = (e) => fail(e.error.message);
  device.lost.then((e) => {
    if (e.reason !== 'destroyed') fail('WebGPU device lost. Reload to reconnect.');
  });
  const context = canvas.getContext('webgpu'),
    format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });
  const models = assets.models ?? (await (await fetch('./models/networks.json')).json());
  const { light, shadow = deployedShadow } = models;
  const room = assets.legacyReflections ? models.room : (assets.reflectionModel ?? deployedReflection);
  const learn = assets.disableResolve ? null : (assets.resolveModel ?? deployedResolve);
  const parity = await validate(device, {
    light,
    room,
    ...(shadow ? { shadow } : {}),
    ...(learn ? { resolve: learn } : {}),
  });
  const controls = assets.controls ?? {};
  const neural = learn
    ? [
        controls.resolve ?? emit('resolveNet', learn),
        'const sharpResolve=' + Boolean(learn.sharp) + ';',
        assets.resolveShader ?? resolveShader,
      ].join('\n')
    : '';
  const probe = assets.shadowProbe?.(device);
  const reference = assets.referenceShader;
  const displayProbe = assets.displayProbe?.(device);
  // Stack two fixed sample planes in one attachment. The native reference
  // supplies its own oversampled dimensions and independently traces every ray.
  const scale = reference ? 1 : (assets.coverageSamples ?? 2);
  if (scale !== 1 && scale !== 2) throw Error('Expected one or two coverage samples');
  const geometry = transportGeometry(assets);
  const refined = refinePlanes(assets, geometry.adjacent, assets.spacing);
  const { mesh, vertexCount, adjacent } = assets.nedo ? addFlashlight(refined) : refined;
  const schedule = gatherSchedule(mesh, vertexCount, assets.data.groups);
  const code = [
    lighting,
    beamShader,
    schedule.shader,
    `const coverageSamples=${scale}; const robustSample=${Boolean(room.robust)};`,
    controls.light ?? emit('patchNet', models.light),
    controls.room ?? emit('roomNet', room),
    controls.shadow ?? shadowShader(shadow),
    assets.nedo ? bannerMotion : 'fn previousPoint(i:u32,p:vec3f)->vec3f{return p;}',
    shader,
    transport,
    probe?.code ?? noProbe,
    reflections,
    stabilization,
    reference ?? '',
    displayProbe?.code ?? '',
    neural,
  ].join('\n');
  const module = device.createShaderModule({ code: assets.transformShader?.(code) ?? code });
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
  if (errors.length) throw Error(errors.map((e) => e.lineNum + ' ' + e.message).join('\n'));
  const { data, poses, images } = assets;

  function buffer(bytes, usage) {
    const b = device.createBuffer({
      size: bytes.byteLength ?? bytes,
      usage: usage | GPUBufferUsage.COPY_DST,
    });
    if (bytes.byteLength) device.queue.writeBuffer(b, 0, bytes);
    return b;
  }
  const vertexBytes = vertexCount * 48;
  const vertices = buffer(
    new Uint8Array(mesh, 0, vertexBytes),
    GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE,
  );
  const indices = buffer(new Uint8Array(mesh, vertexBytes), GPUBufferUsage.INDEX);
  const count = (mesh.byteLength - vertexBytes) / 4;
  const params = new Float32Array(164 + (assets.values?.length ?? 0));
  const uniforms = buffer(params.byteLength, GPUBufferUsage.UNIFORM);
  const gi = new Uint32Array(params.buffer, 336, 4);
  const cache = [
    geometry.triangles,
    geometry.nodes,
    geometry.bounds,
    vertexCount * 64,
    vertexCount * 16,
    adjacent,
  ].map((x, i) =>
    buffer(x, GPUBufferUsage.STORAGE | (assets.observe && i === 4 ? GPUBufferUsage.COPY_SRC : 0)),
  );
  assets.observe?.(cache[4], mesh, vertexCount);
  const cloth = assets.nedo
    ? await createBanners(device, assets, geometry.clothJobs, vertices, cache[0], buffer)
    : null;
  let step = 0,
    hasHistory = false;
  const objects = buffer(data.groups.length * 80, GPUBufferUsage.STORAGE);
  const lastObjects = buffer(data.groups.length * 80, GPUBufferUsage.STORAGE);
  const prior = new Float32Array(data.groups.length * 20);
  const poseData = new Float32Array(poses);
  const bones = buffer(poses, GPUBufferUsage.STORAGE);
  const linear = device.createSampler({
    minFilter: 'linear',
    magFilter: 'linear',
    mipmapFilter: 'linear',
    maxAnisotropy: 4,
  });
  const texture = (w, h, format = 'rgba16float', layers = 1) =>
    device.createTexture({
      size: [w, h, layers],
      format,
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.RENDER_ATTACHMENT |
        (assets.capture ? GPUTextureUsage.COPY_SRC : 0),
    });
  const maps = images.map((image, i) => {
    const size = [image.width, image.height];
    const t = device.createTexture({
      size,
      format: i ? 'rgba8unorm' : 'rgba8unorm-srgb',
      mipLevelCount: 6,
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    if (image.data)
      device.queue.writeTexture({ texture: t }, image.data, { bytesPerRow: image.width * 4 }, size);
    else {
      device.queue.copyExternalImageToTexture({ source: image }, { texture: t }, size);
      image.close();
    }
    return t;
  });
  const mipModule = device.createShaderModule({
    code: `
    @group(0) @binding(0) var s:sampler;
    @group(0) @binding(1) var image:texture_2d<f32>;
    @vertex fn v(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{
      return vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,0.,1.);
    }
    @fragment fn frag(@builtin(position) p:vec4f)->@location(0) vec4f{
      return textureSample(image,s,p.xy*2./vec2f(textureDimensions(image)));
    }`,
  });
  const encoder = device.createCommandEncoder();
  for (const t of maps) {
    const pipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: mipModule, entryPoint: 'v' },
      fragment: { module: mipModule, entryPoint: 'frag', targets: [{ format: t.format }] },
    });
    const level = (baseMipLevel) => t.createView({ baseMipLevel, mipLevelCount: 1 });
    for (let i = 1; i < 6; i++) {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: level(i), loadOp: 'clear', storeOp: 'store' }],
      });
      pass.setPipeline(pipe);
      pass.setBindGroup(
        0,
        device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: linear },
            { binding: 1, resource: level(i - 1) },
          ],
        }),
      );
      pass.draw(3);
      pass.end();
    }
  }
  device.queue.submit([encoder.finish()]);
  const buffers = [
    {
      arrayStride: 48,
      attributes: ['float32x4', 'float32x4', 'float32x2', 'uint8x4', 'unorm8x4'].map(
        (format, shaderLocation) => ({ format, shaderLocation, offset: [0, 16, 32, 40, 44][shaderLocation] }),
      ),
    },
  ];
  const beamSize = 320;
  const beam = device
    .createTexture({
      size: [beamSize, beamSize],
      format: 'r32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    })
    .createView();
  const pipelines = {};
  const slots = {
    beamDepth: [0, 1, 14, 15, 16, 34],
    gather: [0, 1, 2, 3, 6, 13, 14, 15, 16, 17, 20, 35],
    estimate: [0, 1, 3, 6, 13, 17, 18, 19],
    impulse: [0, 1, 2, 13, 14, 15, 16, 18],
    geometry: [0, 1, 2, 3, 4, 5, 6, 20, 27, 35],
    trace: [0, 1, 3, 6, 7, 8, 9, 13, 14, 15, 16, 20, 21, 35],
    reconstruct:
      probe?.bindings ??
      (probe ? [0, 1, 7, 8, 9, 14, 15, 16, 21, 22, 23, 24, 26] : [0, 7, 8, 9, 21, 22, 23, 24]),
    composite: [0, 7, 8, 9, 12, 21, 25],
    bloom: [0, 6, 10],
    finish: [0, 6, 10, 11],
    temporal: [0, 6, 7, 8, 9, 24, 28, 29],
    present: [0, 6, 30],
  };
  if (reference) {
    slots.referenceTrace = slots.trace;
    slots.referenceOutput = [28];
  }
  if (displayProbe) slots.probeDisplay = [0, 7, 8, 9, 24, 28, 31];
  if (learn) slots.present = [30];
  if (cloth) slots.geometry.push(33);
  const timer = assets.profile?.(device, cloth ? ['cloth', ...Object.keys(slots)] : Object.keys(slots));
  await Promise.all(
    Object.keys(slots).map(async (key) => {
      if (key === 'beamDepth' || key === 'gather' || key === 'estimate' || key === 'impulse') {
        pipelines[key] = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module, entryPoint: key },
        });
        return;
      }
      const primary = key === 'geometry';
      const entryPoint =
        learn && key === 'temporal' ? 'learnedTemporal' : learn && key === 'present' ? 'learnedPresent' : key;
      const target = key === 'present' || key === 'referenceOutput' ? format : 'rgba16float';
      pipelines[key] = await device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module, entryPoint: primary ? 'draw' : 'screen', buffers: primary ? buffers : [] },
        fragment: {
          module,
          entryPoint,
          targets: Array.from({ length: primary ? 4 : 1 }, () => ({ format: target })),
        },
        ...(primary
          ? { depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' } }
          : {}),
      });
    }),
  );
  let rt = [],
    views = [],
    groups = [];
  const mapViews = maps.map((t) => t.createView());
  function resize(w, h) {
    if (rt.length && canvas.width === w && canvas.height === h) return;
    canvas.width = w;
    canvas.height = h;
    hasHistory = false;
    for (const t of rt) t.destroy();
    rt = [
      ...Array.from({ length: 9 }, (_, i) =>
        i <= 4 || i === 8
          ? texture(w, h * scale)
          : i === 5
            ? texture(Math.ceil(w / 2), Math.ceil(h / 2))
            : texture(w, h),
      ),
      texture(w, h * scale, 'depth24plus'),
      texture(Math.ceil(w / 4), Math.ceil(h / 4)),
      texture(w, h),
      texture(w, h),
      texture(w, h),
    ];
    views = rt.map((t) => t.createView());
    groups = [0, 1].map((i) => {
      const resources = [
        { buffer: uniforms },
        { buffer: objects },
        { buffer: bones },
        ...mapViews,
        linear,
        views[i],
        views[2],
        views[3],
        views[8],
        views[10],
        views[9],
        { buffer: vertices },
        ...cache.map((buffer) => ({ buffer })),
        { buffer: cache[4] },
        views[4],
        views[5],
        views[7 - i],
        views[1 - i],
        views[6 + i],
      ];
      resources.push(
        probe ? { buffer: probe.buffer } : null,
        { buffer: lastObjects },
        views[11],
        views[13 - i],
        views[12 + i],
        displayProbe ? { buffer: displayProbe.buffer } : null,
      );
      resources[34] = beam;
      resources[35] = beam;
      if (cloth) resources[33] = { buffer: cloth.output };
      return Object.fromEntries(
        Object.entries(slots).map(([key, ids]) => [
          key,
          device.createBindGroup({
            layout: pipelines[key].getBindGroupLayout(0),
            entries: ids.map((binding) => ({ binding, resource: resources[binding] })),
          }),
        ]),
      );
    });
  }
  function draw(frame, transforms, grid = 0) {
    if (frame[67] < params[67]) {
      step = 0;
      hasHistory = false;
    }
    params.set(hasHistory ? params.subarray(0, 16) : frame.subarray(0, 16), 88);
    // Previous viewmodel projection, transform and interpolated skeleton pose.
    const prev = hasHistory ? params : frame;
    params.set(prev.subarray(32, 64), 112);
    params.set(prev.subarray(72, 76), 144);
    params[148] = Math.max(frame[70], prev[70]);
    params[150] = prev[75];
    params[151] = Number(hasHistory && frame[75] !== prev[75]);
    params[149] = Number(
      !!params[151] || (hasHistory && frame.subarray(80, 84).some((v, k) => v !== prev[80 + k])),
    );
    device.queue.writeBuffer(lastObjects, 0, hasHistory ? prior : transforms);
    prior.set(transforms);
    if (assets.values) params.set(assets.values, 164);
    flashlightPose(frame, poseData, params, 152);
    if (hasHistory && prev[76] !== frame[76]) params[149] = 1;
    params.set(frame);
    gi.set([step, +hasHistory, probe?.samples ?? 0, probe?.variant ?? 0]);
    if (reference) gi[2] = grid;
    device.queue.writeBuffer(cache[2], 0, geometry.refit(transforms));
    if (assets.invalidateShadows !== false) params.set(geometry.changed, 104);
    params[111] = geometry.changed[3];
    device.queue.writeBuffer(uniforms, 0, params);
    device.queue.writeBuffer(objects, 0, transforms);
    const enc = device.createCommandEncoder();
    const i = step % 2,
      bindings = groups[i];
    function pass(key, ...targets) {
      const primary = key === 'geometry';
      const rp = enc.beginRenderPass({
        timestampWrites: timer?.writes(key),
        colorAttachments: targets.map((view) => ({ view, loadOp: 'clear', storeOp: 'store' })),
        ...(primary
          ? {
              depthStencilAttachment: {
                view: views[9],
                depthClearValue: 1,
                depthLoadOp: 'clear',
                depthStoreOp: 'store',
              },
            }
          : {}),
      });
      rp.setPipeline(pipelines[key]);
      rp.setBindGroup(0, bindings[key]);
      if (primary) {
        rp.setVertexBuffer(0, vertices);
        rp.setIndexBuffer(indices, 'uint32');
        for (let layer = 0; layer < scale; layer++) {
          rp.setViewport(0, layer * canvas.height, canvas.width, canvas.height, 0, 1);
          rp.setScissorRect(0, layer * canvas.height, canvas.width, canvas.height);
          rp.drawIndexed(count, 1, 0, 0, layer);
        }
      } else rp.draw(3);
      rp.end();
    }
    cloth?.advance(enc, frame[67], timer?.writes('cloth'));
    if (params[155]) {
      const cp = enc.beginComputePass(timer ? { timestampWrites: timer.writes('beamDepth') } : undefined);
      cp.setPipeline(pipelines.beamDepth);
      cp.setBindGroup(0, bindings.beamDepth);
      cp.dispatchWorkgroups(Math.ceil(beamSize / 8), Math.ceil(beamSize / 8));
      cp.end();
    }
    // Native reference captures may supply an independent per-vertex solve.
    if (assets.field) {
      if (assets.field.bytes.byteLength !== cache[4].size) throw Error('Lighting cache size mismatch');
      device.queue.writeBuffer(cache[4], 0, assets.field.bytes);
    } else
      for (const key of ['gather', 'estimate', 'impulse']) {
        if (key === 'impulse' && frame[70] <= 0) continue;
        const cp = enc.beginComputePass(timer ? { timestampWrites: timer.writes(key) } : undefined);
        cp.setPipeline(pipelines[key]);
        cp.setBindGroup(0, bindings[key]);
        // An object visibility change also refreshes reappearing vertices outside this phase.
        const compact = !assets.dense && key === 'gather' && step >= 4 && !params[111] && !params[149];
        const gatherCount = compact ? schedule.jobs : schedule.total;
        cp.dispatchWorkgroups(Math.ceil((key === 'gather' ? gatherCount : vertexCount) / 64));
        cp.end();
      }
    if (!assets.transportOnly) {
      pass('geometry', views[i], views[2], views[3], views[4]);
      if (reference) pass('referenceTrace', views[6 + i]);
      else {
        pass('trace', views[5]);
        pass('reconstruct', views[6 + i]);
      }
      pass('composite', views[8]);
      pass('bloom', views[10]);
      pass('finish', views[11]);
      if (reference) pass('referenceOutput', context.getCurrentTexture().createView());
      else if (displayProbe) pass('probeDisplay', views[12 + i]);
      else {
        pass('temporal', views[12 + i]);
        pass('present', context.getCurrentTexture().createView());
      }
      assets.capture?.([rt[i], rt[2], rt[3], rt[4], rt[6 + i], rt[8], rt[11]]);
    }
    timer?.resolve(enc);
    device.queue.submit([enc.finish()]);
    step++;
    hasHistory = true;
  }
  function restart() {
    step = 0;
    hasHistory = false;
  }
  return {
    draw,
    resize,
    device,
    parity,
    cloth,
    restart,
    schedule,
    get step() {
      return step;
    },
  };
}

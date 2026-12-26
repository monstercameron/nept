import { rangeMesh } from './panels.js';
import { addFlashlight, flashlightPose } from './flashlight.js';
import { maxLights, shadowSize, Transients } from './transients.js';
import returnsShader from './returns.wgsl?raw';
import materials from './materials.wgsl?raw';
import decals from './decals.wgsl?raw';
import transientShader from './transients.wgsl?raw';
import { shutterScale } from './performance.js';
import shutter from './shutter.wgsl?raw';
import beamShader from './flashlight.wgsl?raw';
import { bannerMotion, createBanners } from './banners.js';
import { gatherSchedule } from './schedule.js';
import { configureTraversal } from './gather-order.js';
import resolveShader from './resolve.wgsl?raw';
import deployedReflection from './reflection.json' with { type: 'json' };
import deployedResolve from './resolve.json' with { type: 'json' };
import lighting from './lighting.wgsl?raw';
import { refinePlanes } from './patches.js';
import stabilization from './stabilize.wgsl?raw';
import shader from './range.wgsl?raw';
import { movingCasters } from './shadow-crossing.js';
import crossingShader from './shadow-crossing.wgsl?raw';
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
    ...['color', 'orm', 'normal', 'panels'].map(async (key) =>
      createImageBitmap(await file(key + '.jpg', 'blob'), { colorSpaceConversion: 'none' }),
    ),
  ]);
  return { data, mesh, poses, images, nedo, articulated: true, motionBlur: true };
}

async function openDevice(assets, fail) {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw Error('Shoothouse needs WebGPU. Enable graphics acceleration and reload.');
  const device = await adapter.requestDevice({ requiredFeatures: assets.profile ? ['timestamp-query'] : [] });
  device.onuncapturederror = (e) => fail(e.error.message);
  device.lost.then((e) => {
    if (e.reason !== 'destroyed') fail('WebGPU device lost. Reload to reconnect.');
  });
  return device;
}

function uploadMaps(device, images, linear) {
  const maps = images.map((image, i) => {
    const size = [image.width, image.height];
    const t = device.createTexture({
      size,
      format: i === 1 || i === 2 ? 'rgba8unorm' : 'rgba8unorm-srgb',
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
  return maps;
}

export async function createRangeRenderer(canvas, assets, fail) {
  // Native pairs can share immutable material textures. Each renderer still
  // owns its cloth, links, framebuffer, timestamps and temporal histories.
  const atlas = assets.sharedAtlas;
  const device = atlas?.device ?? (await openDevice(assets, fail));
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
  // Reference and training shaders own their bindings and rejection rules.
  const crossings =
    (learn || assets.shadowCrossings === true) &&
    assets.shadowCrossings !== false &&
    !assets.shadowProbe &&
    !assets.referenceShader &&
    !assets.displayProbe &&
    !assets.resolveShader &&
    !assets.transportOnly;
  const sweep = crossings ? movingCasters() : null;
  const probe = assets.shadowProbe?.(device);
  const reference = assets.referenceShader;
  const displayProbe = assets.displayProbe?.(device);
  // Stack two fixed sample planes in one attachment. The native reference
  // supplies its own oversampled dimensions and independently traces every ray.
  const scale = reference ? 1 : (assets.coverageSamples ?? 2);
  if (scale !== 1 && scale !== 2) throw Error('Expected one or two coverage samples');
  if (assets.articulated) assets = rangeMesh(assets);
  const refined = refinePlanes(assets, null, assets.spacing);
  const geometry = transportGeometry({ ...assets, data: refined.data, mesh: refined.mesh });
  refined.adjacent = refined.overrideAdjacency(geometry.adjacent);
  const { mesh, vertexCount, adjacent } = assets.nedo ? addFlashlight(refined) : refined;
  const schedule = gatherSchedule(mesh, vertexCount, assets.data.groups);
  const anyBlocker = configureTraversal(mesh, vertexCount, schedule, assets.traversal ?? 'direction+first');
  const code = [
    lighting,
    assets.neutralPanels ? 'const panelSaturation=0.;' : 'const panelSaturation=1.;',
    beamShader,
    materials,
    decals,
    transientShader,
    returnsShader,
    schedule.shader,
    `const coverageSamples=${scale}; const robustSample=${Boolean(room.robust)};`,
    controls.light ?? emit('patchNet', models.light),
    controls.room ?? emit('roomNet', room),
    controls.shadow ?? shadowShader(shadow),
    assets.nedo ? bannerMotion : 'fn previousPoint(i:u32,p:vec3f)->vec3f{return p;}',
    shader,
    transport,
    crossings ? crossingShader : (probe?.code ?? noProbe),
    crossings
      ? 'fn shadowHistoryValid(q:vec2i)->bool{return textureLoad(reflections,q,0).a>=0.;}'
      : 'fn shadowHistoryValid(q:vec2i)->bool{return true;}',
    reflections,
    stabilization,
    shutter,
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
  const frameFloats = 168;
  const params = new Float32Array(frameFloats + (assets.values?.length ?? 0));
  let bounceMode = 'full';
  function setBounceMode(mode) {
    if (!['full', 'neutral', 'direct'].includes(mode)) throw Error('Unknown diffuse transport mode');
    if (mode !== bounceMode) {
      bounceMode = mode;
      restart();
    }
  }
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
  const swept = sweep ? buffer(128 * 32, GPUBufferUsage.STORAGE) : null;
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
  const maps = atlas?.maps ?? uploadMaps(device, images, linear);
  if (atlas && !atlas.maps) Object.assign(atlas, { device, maps });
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
  const fx = new Transients();
  const particles = buffer(fx.data.byteLength, GPUBufferUsage.STORAGE);
  const returns = buffer((maxLights + 1) * 128 * 48, GPUBufferUsage.STORAGE);
  const moving = buffer(vertexCount * 16, GPUBufferUsage.STORAGE);
  const links = buffer(vertexCount * 16 * 12, GPUBufferUsage.STORAGE);
  // Native diagnostics can seed world links and measure the raw bounce
  // separately from the filtered camera cache. No extra pass or buffer.
  assets.seedLinks?.(device, links);
  const indirect = buffer(
    vertexCount * 16,
    GPUBufferUsage.STORAGE | (assets.observeIndirect ? GPUBufferUsage.COPY_SRC : 0),
  );
  assets.observeIndirect?.(indirect);
  const lastIndirect = buffer(vertexCount * 16, GPUBufferUsage.STORAGE);
  const pulseDepth = device
    .createTexture({
      size: [shadowSize, shadowSize * maxLights],
      format: 'r32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    })
    .createView();
  const gunDepth = texture(256, 256, 'depth24plus').createView();
  const compareGun = device.createSampler({
    compare: 'less-equal',
    minFilter: 'linear',
    magFilter: 'linear',
  });
  const pipelines = {};
  const slots = {
    beamDepth: [0, 1, 14, 15, 16, 34],
    seedReturns: [0, 1, 3, 6, 13, 14, 15, 16, 36, 41, 42],
    spreadReturns: [0, 1, 2, 13, 14, 15, 16, 43, 44],
    gather: [0, 1, 2, 3, 6, 13, 14, 15, 16, 17, 46],
    exchange: [0, 13, 17, 47, 48, 50],
    estimate: [0, 1, 3, 6, 13, 17, 18, 19, 49, 51],
    impulseDepth: [1, 14, 15, 16, 36, 37],
    gunShadow: [0, 2, 36],
    transientColor: [0, 1, 7, 8, 9, 13, 14, 15, 16, 21, 35, 36, 38, 39, 40],
    geometry: [0, 1, 2, 3, 4, 5, 6, 19, 20, 27, 35, 45],
    trace: [0, 1, 3, 6, 7, 8, 9, 13, 14, 15, 16, 20, 21, 35],
    reconstruct: crossings
      ? [0, 1, 7, 8, 9, 14, 15, 16, 21, 22, 23, 24, 26, 27]
      : (probe?.bindings ??
        (probe ? [0, 1, 7, 8, 9, 14, 15, 16, 21, 22, 23, 24, 26] : [0, 7, 8, 9, 21, 22, 23, 24])),
    composite: [0, 7, 8, 9, 12, 21, 25],
    bloom: [0, 6, 10],
    finish: [0, 6, 7, 10, 11, 36],
    temporal: [0, 6, 7, 8, 9, 24, 28, 29],
    present: [0, 6, 30],
  };
  for (const name of ['geometry', 'trace', 'gather', 'estimate']) slots[name].push(41);
  if (crossings) slots.temporal.push(25);
  if (reference) {
    slots.referenceTrace = slots.trace;
    slots.referenceOutput = [28];
  }
  if (displayProbe) slots.probeDisplay = [0, 7, 8, 9, 24, 28, 31];
  if (assets.motionBlur) slots.present = [0, 6, 7, 8, 30];
  else if (learn) slots.present = [30];
  if (cloth) slots.geometry.push(33);
  const timer = assets.profile?.(device, cloth ? ['cloth', ...Object.keys(slots)] : Object.keys(slots));
  await Promise.all(
    Object.keys(slots).map(async (key) => {
      if (
        [
          'seedReturns',
          'spreadReturns',
          'beamDepth',
          'gather',
          'exchange',
          'estimate',
          'impulseDepth',
        ].includes(key)
      ) {
        pipelines[key] = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module, entryPoint: key },
        });
        return;
      }
      if (key === 'gunShadow') {
        pipelines[key] = await device.createRenderPipelineAsync({
          layout: 'auto',
          vertex: { module, entryPoint: key, buffers },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
        });
        return;
      }
      const primary = key === 'geometry';
      const transient = key === 'transientColor';
      const entryPoint =
        key === 'present' && assets.motionBlur
          ? 'shutterPresent'
          : learn && key === 'temporal'
            ? 'learnedTemporal'
            : learn && key === 'present'
              ? 'learnedPresent'
              : key;
      const target = key === 'present' || key === 'referenceOutput' ? format : 'rgba16float';
      pipelines[key] = await device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: {
          module,
          entryPoint: primary ? 'draw' : transient ? 'effectQuad' : 'screen',
          buffers: primary ? buffers : [],
        },
        ...(transient ? { primitive: { topology: 'triangle-strip' } } : {}),
        fragment: {
          module,
          entryPoint,
          ...(key === 'trace' ? { constants: { firstStripBlocker: Number(anyBlocker) } } : {}),
          targets: transient
            ? [
                {
                  format: target,
                  blend: {
                    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
                    // Composite starts at one. Retain the fraction of the
                    // underlying surface still visible through all particles.
                    alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha' },
                  },
                },
              ]
            : Array.from({ length: primary ? 4 : 1 }, () => ({ format: target })),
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
        ...mapViews.slice(0, 3),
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
        swept ? { buffer: swept } : probe ? { buffer: probe.buffer } : null,
        { buffer: lastObjects },
        views[11],
        views[13 - i],
        views[12 + i],
        displayProbe ? { buffer: displayProbe.buffer } : null,
      );
      resources[41] = mapViews[3] ?? mapViews[0];
      resources[42] = resources[43] = { buffer: returns };
      resources[44] = resources[45] = { buffer: moving };
      resources[46] = resources[47] = { buffer: links };
      resources[48] = resources[49] = { buffer: indirect };
      resources[50] = resources[51] = { buffer: lastIndirect };
      resources[34] = beam;
      resources[35] = beam;
      resources[36] = { buffer: particles };
      resources[37] = resources[38] = pulseDepth;
      resources[39] = gunDepth;
      resources[40] = compareGun;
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
  let hadLights = false,
    lastShots = 0;
  function draw(frame, transforms, grid = 0, debris) {
    if (frame[67] < params[67]) {
      step = 0;
      hasHistory = false;
    }
    params.set(hasHistory ? params.subarray(0, 16) : frame.subarray(0, 16), 88);
    // Previous viewmodel projection, transform and interpolated skeleton pose.
    const prev = hasHistory ? params : frame;
    params.set(prev.subarray(32, 64), 112);
    params.set(prev.subarray(72, 76), 144);
    // Preserve the peak when input arrives between two rendered frames.
    const fired =
      hasHistory && frame[77] > lastShots && (frame[70] > 0 || debris?.clock - debris?.lastShot < 0.115);
    lastShots = frame[77];
    const priorFlash = prev[70];
    const elapsed = frame[67] - prev[67];
    params[150] = prev[75];
    params[151] = Number(hasHistory && frame[75] !== prev[75]);
    params[149] = Number(
      !!params[151] || (hasHistory && frame.subarray(80, 84).some((v, k) => v !== prev[80 + k])),
    );
    device.queue.writeBuffer(lastObjects, 0, hasHistory ? prior : transforms);
    prior.set(transforms);
    params[164] = Number(bounceMode !== 'direct');
    params[165] = Number(bounceMode === 'full');
    if (assets.values) params.set(assets.values, frameFloats);
    flashlightPose(frame, poseData, params, 152);
    const exposureChanged = hasHistory && prev[71] !== frame[71];
    const beamChanged = hasHistory && prev[76] !== frame[76];
    if (beamChanged) params[149] = 1;
    params.set(frame);
    if (fired) params[70] = 1;
    const batch = fx.pack(params, poseData, debris);
    // Ballistic gravity is consumed by fx.pack. The lens needs aim instead.
    const movingLights = fx.lights + params[155];
    params[166] = fx.lights;
    params[167] = Number(movingLights > 0 && params[164] && assets.movingBounce !== false);
    params[77] = fx.waves;
    params[78] = debris?.zoom ?? 0;
    params[79] = hasHistory && assets.motionBlur ? shutterScale(elapsed, assets.pacer?.unlocked) : 0;
    if (batch.length) device.queue.writeBuffer(particles, 0, batch);
    params[148] = Math.max(params[70], priorFlash, Number(fx.lights > 0 || (hasHistory && hadLights)));
    hadLights = fx.lights > 0;
    gi.set([
      step,
      Number(hasHistory && !beamChanged && !exposureChanged),
      probe?.samples ?? 0,
      probe?.variant ?? 0,
    ]);
    if (reference) gi[2] = grid;
    device.queue.writeBuffer(cache[2], 0, geometry.refit(transforms));
    if (sweep) device.queue.writeBuffer(swept, 0, sweep(geometry.bounds, hasHistory));
    if (assets.invalidateShadows !== false) params.set(geometry.changed, 104);
    params[111] = geometry.changed[3];
    device.queue.writeBuffer(uniforms, 0, params);
    device.queue.writeBuffer(objects, 0, transforms);
    const enc = device.createCommandEncoder();
    const i = step % 2,
      bindings = groups[i];
    function pass(key, ...targets) {
      const primary = key === 'geometry';
      const transient = key === 'transientColor';
      const rp = enc.beginRenderPass({
        timestampWrites: timer?.writes(key),
        colorAttachments: targets.map((view) => ({
          view,
          loadOp: transient ? 'load' : 'clear',
          storeOp: 'store',
        })),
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
      } else if (transient) {
        for (let layer = 0; layer < scale; layer++) {
          rp.setViewport(0, layer * canvas.height, canvas.width, canvas.height, 0, 1);
          rp.setScissorRect(0, layer * canvas.height, canvas.width, canvas.height);
          rp.draw(4, fx.count);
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
      for (const key of ['gather', 'exchange', 'estimate']) {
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
      if (params[70] > 0) {
        const rp = enc.beginRenderPass({
          timestampWrites: timer?.writes('gunShadow'),
          colorAttachments: [],
          depthStencilAttachment: {
            view: gunDepth,
            depthClearValue: 1,
            depthLoadOp: 'clear',
            depthStoreOp: 'store',
          },
        });
        rp.setPipeline(pipelines.gunShadow);
        rp.setBindGroup(0, bindings.gunShadow);
        rp.setVertexBuffer(0, vertices);
        rp.setIndexBuffer(indices, 'uint32');
        rp.drawIndexed(data.groups[0].count);
        const lamp = count - (refined.mesh.byteLength - refined.vertexCount * 48) / 4;
        if (lamp) rp.drawIndexed(lamp, 1, count - lamp);
        rp.end();
      }
      if (fx.lights) {
        const cp = enc.beginComputePass(
          timer ? { timestampWrites: timer.writes('impulseDepth') } : undefined,
        );
        cp.setPipeline(pipelines.impulseDepth);
        cp.setBindGroup(0, bindings.impulseDepth);
        cp.dispatchWorkgroups(Math.ceil(shadowSize / 8), Math.ceil(shadowSize / 8), fx.lights);
        cp.end();
      }
      if (params[167]) {
        for (const key of ['seedReturns', 'spreadReturns']) {
          const cp = enc.beginComputePass(timer ? { timestampWrites: timer.writes(key) } : undefined);
          cp.setPipeline(pipelines[key]);
          cp.setBindGroup(0, bindings[key]);
          if (key === 'seedReturns') cp.dispatchWorkgroups(2, movingLights);
          else cp.dispatchWorkgroups(Math.ceil(vertexCount / 64));
          cp.end();
        }
      }
      pass('geometry', views[i], views[2], views[3], views[4]);
      if (reference) pass('referenceTrace', views[6 + i]);
      else {
        pass('trace', views[5]);
        pass('reconstruct', views[6 + i]);
      }
      pass('composite', views[8]);
      if (fx.count) pass('transientColor', views[8]);
      pass('bloom', views[10]);
      pass('finish', views[11]);
      if (reference) pass('referenceOutput', context.getCurrentTexture().createView());
      else if (displayProbe) pass('probeDisplay', views[12 + i]);
      else {
        pass('temporal', views[12 + i]);
        pass('present', context.getCurrentTexture().createView());
      }
      assets.capture?.([rt[i], rt[2], rt[3], rt[4], rt[6 + i], rt[8], rt[11], rt[12 + i], rt[5]]);
    }
    const updateCollision = cloth?.snapshot(enc);
    timer?.resolve(enc);
    device.queue.submit([enc.finish()]);
    updateCollision?.().catch(fail);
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
    setBounceMode,
    get bounceMode() {
      return bounceMode;
    },
    get step() {
      return step;
    },
  };
}

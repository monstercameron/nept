import * as T from 'three';
import { flatten } from './mesh.js';
import { emit, validate } from './network.js';
import scene from './scene.wgsl?raw';
import pixels from './pixels.wgsl?raw';
import temporal from './temporal.wgsl?raw';
import { temporalSettings } from './temporal.js';

const fmt = 'rgba16float';
export async function startGPU(canvas, onError, fixtures) {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter)
    throw Error(
      'WebGPU unavailable. Open this address in Chrome or Edge with graphics acceleration enabled.',
    );
  const timer = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({ requiredFeatures: timer ? ['timestamp-query'] : [] });
  device.onuncapturederror = (e) => onError(e.error.message);
  device.lost.then((e) => onError('GPU device lost. ' + e.message));
  const ctx = canvas.getContext('webgpu'),
    format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'opaque' });
  const models = fixtures ?? (await (await fetch('./models/networks.json')).json());
  const parity = await validate(device, models);
  const code = [
    emit('patchNet', models.light),
    emit('roomNet', models.room),
    emit('bayNet', models.bay),
    scene,
    pixels,
    temporal,
  ].join('\n');
  const module = device.createShaderModule({ code });
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
  if (errors.length)
    throw Error(
      errors
        .map((m) => m.lineNum + ' ' + m.message + ' ' + code.split('\n')[m.lineNum - 1]?.slice(0, 80))
        .join('\n'),
    );
  const pipelines = {};
  await Promise.all(
    ['gather', 'estimate', 'geometry', 'trace', 'reconstruct', 'temporal', 'present'].map(async (key) => {
      if (key === 'gather' || key === 'estimate') {
        pipelines[key] = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module, entryPoint: key },
        });
        return;
      }
      const geo = key === 'geometry';
      pipelines[key] = await device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module, entryPoint: geo ? 'primary' : 'screen' },
        fragment: {
          module,
          entryPoint: key,
          targets: Array.from({ length: geo ? 4 : 1 }, () => ({ format: key === 'present' ? format : fmt })),
        },
        ...(geo
          ? { depthStencil: { depthWriteEnabled: true, depthCompare: 'less', format: 'depth24plus' } }
          : {}),
      });
    }),
  );
  const alloc = (size, usage) => device.createBuffer({ size, usage });
  const storage = (data) => {
    const buf = alloc(
      typeof data === 'number' ? data : data.byteLength,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    );
    if (typeof data !== 'number') device.queue.writeBuffer(buf, 0, data);
    return buf;
  };
  const frame = new ArrayBuffer(272),
    floats = new Float32Array(frame),
    ints = new Uint32Array(frame);
  const uniform = alloc(frame.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  let queries,
    resolve,
    read,
    pending = false,
    gpuMS = 0;
  if (timer) {
    queries = device.createQuerySet({ type: 'timestamp', count: 2 });
    resolve = alloc(16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC);
    read = alloc(16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
  }
  let meshes = [],
    textures = [],
    groups = [],
    dims,
    depth,
    step = 0,
    accum = 0,
    parityIndex = 0,
    prevVP,
    prevMove;
  let atlas,
    previousJitter = [0, 0];
  const sampler = device.createSampler({
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    magFilter: 'linear',
    minFilter: 'linear',
  });
  const linearClamp = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const slots = {
    gather: [0, 1, 2, 3, 4, 5],
    estimate: [0, 1, 4, 5],
    geometry: [0, 1, 2, 6, 15, 16],
    trace: [0, 1, 2, 3, 6, 7, 8, 9, 10, 15, 16],
    reconstruct: [0, 7, 8, 9, 11, 12, 13],
    temporal: [0, 7, 8, 9, 13, 14, 17, 18],
    present: [0, 14],
    filtered: [0, 14],
  };
  pipelines.filtered = pipelines.present;
  function bind() {
    if (!meshes.length || !textures.length) return;
    const [v, t, b, s, g] = meshes;
    groups = [0, 1].map((i) => {
      const resources = [
        uniform,
        v,
        t,
        b,
        s,
        g,
        g,
        ...[textures[i], ...textures.slice(2, 6), textures[7 - i], textures[1 - i], textures[6 + i]].map(
          (tex) => tex.createView(),
        ),
        atlas.createView({ dimension: '2d-array' }),
        sampler,
        textures[9 - i].createView(),
        linearClamp,
      ];
      return Object.fromEntries(
        Object.entries(slots).map(([key, indices]) => [
          key,
          device.createBindGroup({
            layout: pipelines[key].getBindGroupLayout(0),
            entries: indices.map((binding) => ({
              binding,
              resource:
                binding < 7
                  ? { buffer: resources[binding] }
                  : key === 'filtered'
                    ? textures[8 + i].createView()
                    : resources[binding],
            })),
          }),
        ]),
      );
    });
  }
  function reset() {
    step = 0;
    accum = 0;
    prevVP = prevMove = null;
  }
  function load(root) {
    const data = flatten(root);
    atlas?.destroy();
    const rgb = root.userData.atlas;
    const size = rgb ? [256, 256, rgb.length / (256 * 256 * 3)] : [1, 1, 1];
    atlas = device.createTexture({
      size,
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    if (rgb) {
      const rgba = new Uint8Array((rgb.length / 3) * 4);
      for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
        rgba[j] = rgb[i];
        rgba[j + 1] = rgb[i + 1];
        rgba[j + 2] = rgb[i + 2];
        rgba[j + 3] = 255;
      }
      device.queue.writeTexture({ texture: atlas }, rgba, { bytesPerRow: 1024, rowsPerImage: 256 }, size);
    }
    for (const buf of meshes) buf.destroy();
    meshes = [
      storage(data.vertices),
      storage(data.tris),
      storage(data.nodes),
      storage(data.count * 32),
      storage(data.count * 16),
    ];
    dims = {
      vertices: data.count,
      triangles: data.tris.length / 4,
      nodes: data.nodes.length / 8,
      cut: data.cut,
    };
    bind();
    reset();
    return dims;
  }
  function resize(w, h) {
    if (canvas.width === w && canvas.height === h && textures.length) return;
    canvas.width = w;
    canvas.height = h;
    for (const tex of textures) tex.destroy();
    depth?.destroy();
    const tex = (format) =>
      device.createTexture({
        size: [w, h],
        format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
    textures = Array.from({ length: 10 }, () => tex(fmt));
    depth = tex('depth24plus');
    bind();
    reset();
  }
  function draw(camera, cfg, opts, time) {
    camera.updateMatrixWorld();
    const vp = new T.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    const move = cfg.motion.map((x, i) => x * Math.sin(time * (i === 0 ? 0.8 : 1.42)));
    if (!prevVP || !vp.equals(prevVP) || prevMove.some((x, i) => x !== move[i])) accum = 0;
    floats.set(vp.elements);
    floats.set((prevVP || vp).elements, 16);
    floats.set([...camera.position.toArray(), time], 32);
    floats.set([...cfg.light, cfg.span], 36);
    const cameraMoving = !!prevVP && vp.elements.some((v, i) => Math.abs(v - prevVP.elements[i]) > 1e-5);
    const objectMoving = !!prevMove && prevMove.some((x, i) => x !== move[i]);
    const { level, jitter } = temporalSettings(
      opts,
      step,
      cameraMoving,
      previousJitter,
      objectMoving,
      canvas.height,
    );
    previousJitter = jitter.slice(0, 2);
    floats.set([...move, cfg.power], 40);
    floats.set([...(prevMove || move), level], 44);
    floats.set([...cfg.focus, Number(cameraMoving)], 48);
    floats.set(jitter, 64);
    ints.set(
      [opts.mode, dims.vertices, dims.cut, dims.nodes, step, opts.pattern, opts.scene, opts.layer],
      52,
    );
    floats.set([canvas.width, canvas.height, accum, opts.exposure], 60);
    device.queue.writeBuffer(uniform, 0, frame);
    const encoder = device.createCommandEncoder(),
      i = parityIndex;
    const measure = timer && !pending && step % 8 === 0;
    const stamp = (first) =>
      measure
        ? {
            timestampWrites: {
              querySet: queries,
              ...(first ? { beginningOfPassWriteIndex: 0 } : { endOfPassWriteIndex: 1 }),
            },
          }
        : {};
    const set = (pass, key) => {
      pass.setPipeline(pipelines[key]);
      pass.setBindGroup(0, groups[i][key]);
    };
    const skipCache = opts.mode === 4 || opts.layer === 3 || opts.layer === 1;
    if (!skipCache)
      for (const key of ['gather', 'estimate']) {
        const pass = encoder.beginComputePass(key === 'gather' ? stamp(true) : {});
        set(pass, key);
        pass.dispatchWorkgroups(
          Math.min(1024, Math.ceil(dims.vertices / 64)),
          Math.ceil(dims.vertices / 65536),
        );
        pass.end();
      }
    function render(key, targets) {
      const geo = key === 'geometry';
      const pass = encoder.beginRenderPass({
        colorAttachments: targets.map((tex) => ({
          view: tex.createView(),
          clearValue: [0, 0, 0, 0],
          loadOp: 'clear',
          storeOp: 'store',
        })),
        ...(geo
          ? {
              depthStencilAttachment: {
                view: depth.createView(),
                depthClearValue: 1,
                depthLoadOp: 'clear',
                depthStoreOp: 'discard',
              },
            }
          : {}),
        ...(key === 'present' || key === 'filtered' ? stamp(false) : geo && skipCache ? stamp(true) : {}),
      });
      set(pass, key);
      pass.draw(geo ? dims.triangles * 3 : 3);
      pass.end();
    }
    render('geometry', [textures[i], textures[2], textures[3], textures[4]]);
    render('trace', [textures[5]]);
    render('reconstruct', [textures[6 + i]]);
    if (level) render('temporal', [textures[8 + i]]);
    render(level ? 'filtered' : 'present', [ctx.getCurrentTexture()]);
    if (measure) {
      encoder.resolveQuerySet(queries, 0, 2, resolve, 0);
      encoder.copyBufferToBuffer(resolve, 0, read, 0, 16);
    }
    device.queue.submit([encoder.finish()]);
    if (measure) {
      pending = true;
      read
        .mapAsync(GPUMapMode.READ)
        .then(() => {
          const t = new BigUint64Array(read.getMappedRange());
          gpuMS = Number(t[1] - t[0]) / 1e6;
          read.unmap();
        })
        .catch(() => {})
        .finally(() => {
          pending = false;
        });
    }
    parityIndex = 1 - i;
    prevVP = vp;
    prevMove = move;
    step++;
    accum++;
    return { gpuMS, step, accum };
  }
  return { device, load, resize, reset, draw, parity, vendor: adapter.info.vendor, timer };
}

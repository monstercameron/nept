// Run the unmodified range transport beside an offline reference that shares
// its shader functions, mesh, BVH and textures. Native Dawn, no browser.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { freemem } from 'node:os';
import { fileURLToPath } from 'node:url';

export const here = fileURLToPath(new URL('.', import.meta.url));
export const allOff = 0xfff;
export const channels = 13;
export const box = { lo: [-7.3, -1.2, -2.4], hi: [7.3, 2.55, 29.6] };
// exchange() adds two links per pair and divides by the number of pairs, so
// one ray carries twice diffuseGain. "handoff" keeps the constant as written.
export const diffuseGain = 0.462416;
export const gains = { live: 2 * diffuseGain, handoff: diffuseGain };
export const modes = { plain: 0, nearest: 1, live: 2 };
export const flags = { directCap: 1, linkCap: 2, constant: 4, ignoreOthers: 8, ignoreOwn: 16 };

const lastLine = 'bounce[i]=vec4f(max(y,vec3f(0)),state);';
const linkStart = 'fn linkedEnergy(l:vec2u,reset:bool)->vec3f{';
const emptyLink = 'if l.x==0u{return vec3f(0);}';
export const probes = {
  // Raw output of exchange before spatial smoothing and slope prediction.
  indirect: { [lastLine]: 'bounce[i]=vec4f(incoming[i].rgb,1.);' },
  // What a secondary ray reads at a vertex, with practical power in alpha.
  direct: { [lastLine]: 'bounce[i]=vec4f(obs.direct.rgb,unpack2x16float(obs.powers).y);' },
  // Unit energy on every valid link isolates the pair normalization.
  constant: {
    [lastLine]: 'bounce[i]=vec4f(incoming[i].rgb,1.);',
    [linkStart + '\n  ' + emptyLink]: `${linkStart}\n  ${emptyLink}\n  if f.gi.x<0xffffffffu{return vec3f(1);}`,
  },
};
export function patch(code, name) {
  assert(probes[name], 'Unknown probe ' + name);
  code = code.replaceAll('\r\n', '\n');
  for (const [from, to] of Object.entries(probes[name])) {
    assert.equal(code.split(from).length, 2, 'Expected one probe insertion point: ' + from);
    code = code.replace(from, () => to);
  }
  return code;
}

const uses = {
  teachDirect: [0, 1, 13, 14, 15, 16, 60, 61],
  teachCombine: [61, 62, 64],
  teachSolve: [0, 1, 3, 6, 13, 14, 15, 16, 41, 60, 62, 63],
  teachQuery: [0, 1, 3, 6, 13, 14, 15, 16, 41, 60, 63, 67, 68],
  teachTrace: [0, 1, 3, 6, 13, 14, 15, 16, 41, 60, 67, 68],
  teachTrim: [14, 60, 65],
  teachTally: [18, 60, 66],
};

export async function openLab({ probe = 'indirect', clock = 2 } = {}) {
  // The native tools locate assets relative to demo/.
  assert(freemem() > 4 * 2 ** 30, 'Less than 4 GB of memory is free');
  process.chdir(fileURLToPath(new URL('../../demo/', import.meta.url)));
  assert.notEqual(process.env.RANGE_CLOTH, '1', 'Use rest-pose fabric: unset RANGE_CLOTH');
  const { openRange, assets } = await import('../../demo/tools/range-native.mjs');
  const { InteractiveRange } = await import('../../demo/src/range/gameplay.js');
  const { first, count: clothCount } = await import('../../demo/src/range/banner-mesh.js');
  let code, mesh, vertices;
  const { renderer } = await openRange(128, 72, {
    articulated: true,
    transportOnly: true,
    transformShader: (text) => (code = patch(text, probe)),
    observe(_, m, n) {
      mesh = m;
      vertices = n;
    },
  });
  const { device } = renderer;
  // resize() rebuilds every bind group. Each binding number always names the
  // same buffer or static texture, except the screen textures we never use.
  const found = {};
  const create = device.createBindGroup;
  device.createBindGroup = (d) => {
    for (const { binding, resource } of d.entries) found[binding] ??= resource;
    return create.call(device, d);
  };
  renderer.resize(192, 108);
  device.createBindGroup = create;
  for (const id of [0, 1, 3, 6, 13, 14, 15, 16, 18, 41]) assert(found[id], 'Missing renderer binding ' + id);

  const module = device.createShaderModule({ code: code + '\n' + readFileSync(here + 'teach.wgsl', 'utf8') });
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
  assert(!errors.length, errors.map((e) => e.lineNum + ' ' + e.message).join('\n'));
  const pipes = {};
  await Promise.all(
    Object.keys(uses).map(async (entryPoint) => {
      pipes[entryPoint] = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint },
      });
    }),
  );
  const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const buffer = (size, usage = S) => device.createBuffer({ size, usage });
  const params = buffer(48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  const attributes = new Float32Array(mesh, 0, vertices * 12);
  const faces = new Uint32Array(mesh, vertices * 48);
  const fieldBytes = vertices * channels * 16;
  const mine = {
    60: { buffer: params },
    61: { buffer: buffer(fieldBytes) },
    62: { buffer: buffer(fieldBytes) },
    65: { buffer: buffer(found[14].buffer.size) },
    66: { buffer: buffer(vertices * 32) },
  };
  mine[63] = mine[64] = { buffer: buffer(fieldBytes) };

  const game = new InteractiveRange(assets);
  game.reset();
  game.clock = clock;
  game.drawWeapon = false;
  game.eye.set(0, 0.4, 1.04);
  game.update(0, 16 / 9, false);
  game.frame.set([192, 108], 68);
  game.frame[70] = 0;
  game.frame[71] = 1;
  game.frame[76] = 0;
  const groups = game.groups;
  const objects = buffer(groups.length * 80);

  const settings = {};
  function set(values) {
    Object.assign(settings, values);
    const s = settings,
      a = new ArrayBuffer(48);
    new Uint32Array(a).set([s.count, s.rays, s.pass, s.seed, s.mode, s.mask, s.flags, s.depth]);
    new Float32Array(a, 32).set([s.gain, s.alpha]);
    new Uint32Array(a, 40).set([first, first + clothCount]);
    device.queue.writeBuffer(params, 0, a);
  }
  set({ count: 0, rays: 1, pass: 0, seed: 1, mode: 0, mask: 0, flags: 0, depth: 12, gain: gains.live, alpha: 1 });
  function dispatch(name, items) {
    const enc = device.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(pipes[name]);
    cp.setBindGroup(
      0,
      create.call(device, {
        layout: pipes[name].getBindGroupLayout(0),
        entries: uses[name].map((binding) => ({ binding, resource: mine[binding] ?? found[binding] })),
      }),
    );
    cp.dispatchWorkgroups(Math.ceil(items / 64));
    cp.end();
    device.queue.submit([enc.finish()]);
  }
  function clear(b) {
    const enc = device.createCommandEncoder();
    enc.clearBuffer(b);
    device.queue.submit([enc.finish()]);
  }
  const idle = () => device.queue.onSubmittedWorkDone();
  async function read(b, bytes = b.size) {
    const staging = buffer(bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(b, 0, staging, 0, bytes);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(staging.getMappedRange().slice(0));
    staging.destroy();
    return out;
  }
  // One frame also uploads the switches read by emission() and stripCenter().
  function hold(mask) {
    game.frame[75] = mask;
    renderer.restart();
    renderer.draw(game.frame, game.transforms);
  }

  // Solve the shared surface field. movers:false leaves group 1 only, and
  // cloth:false also removes the banners, which the exporter puts in group 1.
  async function solve(options) {
    const o = {
      movers: false, cloth: false, mode: 'nearest', mask: 0, flags: 0, gain: gains.live,
      seed: 1, taps: 16, rays: 8, burn: 12, keep: 64, ...options,
    };
    assert(o.mode in modes, 'Unknown mode ' + o.mode);
    assert(o.mode === 'live' || o.mask === 0, 'An additive basis is always solved with every circuit on');
    assert(o.mode === 'live' || !(o.flags & 3), 'Caps depend on which circuits are on. Use live mode');
    hold(o.mask);
    const states = game.transforms.slice();
    if (!o.movers) for (let id = 2; id < groups.length; id++) states[id * 20 + 19] = 0;
    device.queue.writeBuffer(objects, 0, states);
    mine[1] = { buffer: objects };
    delete mine[14];
    const base = { mode: modes[o.mode], mask: o.mask, flags: o.flags, gain: o.gain, seed: o.seed };
    if (!o.cloth) {
      set({ ...base, pass: 0 });
      dispatch('teachTrim', found[14].buffer.size / 48);
      mine[14] = mine[65];
    }
    clear(mine[62].buffer);
    set({ ...base, pass: 0, rays: o.taps });
    dispatch('teachDirect', vertices);
    dispatch('teachCombine', vertices);
    for (let i = 0; i < o.burn + o.keep; i++) {
      set({ pass: i + 1, rays: o.rays, alpha: i < o.burn ? 1 : 1 / (i - o.burn + 1) });
      dispatch('teachSolve', vertices);
      dispatch('teachCombine', vertices);
      if (i % 8 === 7) await idle();
    }
    await idle();
    return o;
  }
  // points: [position, own group or 0, normal, 0] per row. Returns two independent halves
  // per point in the handoff's 84-float layout, plus per-point diagnostics.
  async function query(points, { paths = 1024, seed = 1, trace = false, depth = 12, batch = 64, flags: bits = settings.flags } = {}) {
    const total = points.length / 8,
      records = new Float32Array(total * 84),
      notes = new Float32Array(total * 6);
    const passes = 2 * Math.ceil(paths / (2 * batch)),
      chunk = 16384;
    for (let start = 0; start < total; start += chunk) {
      const n = Math.min(chunk, total - start);
      mine[67] = { buffer: buffer(n * 32) };
      mine[68] = { buffer: buffer(n * 2 * channels * 16) };
      device.queue.writeBuffer(mine[67].buffer, 0, points.slice(start * 8, (start + n) * 8));
      for (let i = 0; i < passes; i++) {
        // Chunks and field iterations never share a random stream.
        set({ count: n, rays: batch, pass: i, seed: 0x40000000 + seed * 4096 + start / chunk, depth, flags: bits });
        dispatch(trace ? 'teachTrace' : 'teachQuery', n);
        if (i % 4 === 3) await idle();
      }
      const a = await read(mine[68].buffer);
      for (let q = 0; q < n; q++) {
        const at = (start + q) * 84;
        for (let k = 0; k < 3; k++) {
          records[at + k] = points[(start + q) * 8 + k];
          records[at + 3 + k] = points[(start + q) * 8 + 4 + k];
        }
        for (let c = 0; c < 2 * channels; c++)
          for (let k = 0; k < 3; k++)
            records[at + 6 + c * 3 + k] = a[(q * 2 * channels + c) * 4 + k] / ((passes / 2) * batch);
        for (let c = 0; c < 6; c++)
          notes[(start + q) * 6 + c] = (a[(q * 26 + c) * 4 + 3] + a[(q * 26 + 13 + c) * 4 + 3]) / (c ? passes * batch : 1);
      }
      mine[67].buffer.destroy();
      mine[68].buffer.destroy();
    }
    return { records, notes, paths: passes * batch };
  }
  // Hold the pose and average the production solver after it settles.
  async function live(mask, { burn = 240, frames = 960 } = {}) {
    assert(frames % 2 === 0);
    hold(mask);
    clear(mine[66].buffer);
    for (let i = 1; i < burn + frames; i++) {
      renderer.draw(game.frame, game.transforms);
      if (i >= burn) {
        set({ pass: Number(i >= burn + frames / 2) });
        dispatch('teachTally', vertices);
      }
      if (i % 8 === 0) await idle();
    }
    const sums = await read(mine[66].buffer);
    const half = [frames / 2, frames / 2];
    return half.map((n, h) => sums.subarray(h * vertices * 4, (h + 1) * vertices * 4).map((v) => v / n));
  }

  // World-space receivers for every visible rigid mover vertex. The fabric is
  // in group 1 and has to be selected by vertex range instead.
  function receivers(kind = 'movers') {
    const rows = [],
      owner = [];
    const t = game.transforms;
    for (let i = 0; i < vertices; i++) {
      const a = attributes.subarray(i * 12, i * 12 + 8),
        id = a[3];
      const cloth = i >= first && i < first + clothCount;
      const wanted = kind === 'cloth' ? cloth : id > 1 && id < groups.length;
      if (!wanted || t[id * 20 + 19] < 0.5) continue;
      const m = t.subarray(id * 20, id * 20 + 16);
      const p = [0, 1, 2].map((k) => m[k] * a[0] + m[4 + k] * a[1] + m[8 + k] * a[2] + m[12 + k]);
      const n = [0, 1, 2].map((k) => m[k] * a[4] + m[4 + k] * a[5] + m[8 + k] * a[6]);
      const len = Math.hypot(...n);
      if (len < 0.01) continue;
      rows.push(...p, id, ...n.map((v) => v / len), 0);
      owner.push(i, id, groups[id].kind);
    }
    return { points: new Float32Array(rows), owner: new Int32Array(owner) };
  }
  return {
    solve, query, live, receivers, read, game, groups, vertices, attributes, faces,
    direct: () => read(mine[61].buffer),
    // Frees every buffer and texture of this renderer before the next one opens.
    async dispose() {
      await idle();
      device.destroy();
    },
    cloth: [first, first + clothCount],
    adapter: device.adapterInfo?.description ?? 'unknown',
  };
}

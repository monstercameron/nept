// A moving shadow need not move the receiver or cause a visibility toggle.
// Keep all other transforms fixed and measure both lag and noise on the wood.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { openRange, Shoothouse, assets, python } from '../range-native.mjs';
import { lead, motion, tail, trailScore, passesTrailCheck } from './shadow-trail-score.mjs';
import { shadowFeedback, sweptOnly } from './shadow-feedback.mjs';

const [tag, size = '640', gridText = '8'] = process.argv.slice(2);
const width = Number(size),
  height = (width * 9) / 16,
  grid = Number(gridText),
  warmup = 96;
assert(/^[a-zA-Z0-9_-]+$/.test(tag ?? '') && tag);
assert(width >= 640 && width % 64 === 0 && Number.isInteger(grid) && grid >= 2 && grid <= 16);
const dir = '.research/range-quality/' + tag;
mkdirSync('.research/range-quality', { recursive: true });
mkdirSync(dir);
const variant = process.env.SHADOW_FEEDBACK ?? 'crossing';
const report = { width, height, grid, warmup, motion, tail, variant, cases: [] };
const cases = [
  { id: 11, dx: 0.32, bottle: true },
  { id: 8, dx: 0.14, bottle: true },
  { id: 14, dx: 0.12, bottle: false },
];
const game = new Shoothouse(assets);
// A slide must keep the whole base on the table. A ray against the room
// alone avoids accidentally accepting another movable object as support.
game.update(0, width / height);
for (const { id, dx } of cases) {
  const g = game.groups[id];
  for (let i = 0; i <= motion; i++) {
    for (const side of [-1, 1]) {
      for (const end of [-1, 1]) {
        const p = g.home.clone();
        p.x += (dx * i) / motion + side * g.half[0];
        p.z += end * g.half[2];
        game.ray.set(p, new Vector3(0, -1, 0));
        const hit = game.ray.intersectObject(game.groups[1].node)[0];
        assert(hit && Math.abs(hit.distance - g.half[1]) < 0.005, 'Unsupported slide ' + id);
      }
    }
  }
}
const atlas = {};
const controls = [];
const cropWidth = width / 2,
  cropHeight = Math.floor(height / 3),
  pixels = cropWidth * cropHeight,
  plane = 8 * pixels;
const origin = [width / 4, Math.floor(height * 0.4)];
const crops = [];

function replaceOne(code, from, to) {
  assert.equal(code.split(from).length, 2, 'Expected one shader marker ' + from);
  return code.replace(from, to);
}

const dense = `
fn recordShadow(q:vec2i,p:vec3f,n:vec3f,a:vec4f,b:vec4f,s:f32)->f32{
  let g=f.gi.z;
  if g==0u || abs(p.y+.349)>.035 || abs(p.z-4.77)>.46 {return s;}
  let share=stripShare(textureLoad(irradianceMap,q,0).a);
  var sum=0.;
  for(var y=0u;y<g;y++){for(var x=0u;x<g;x++){
    let offset=(vec2f(f32(x),f32(y))+.5)/f32(g)-.5;
    sum+=stripShadow(p,n,offset,share);
  }}
  return sum/f32(g*g);
}`;

async function setup(mode) {
  let targets, probe;
  const reference = mode === 'reference';
  const { renderer } = await openRange(width, height, {
    shadowCrossings: mode === 'crossing' || mode === 'swept',
    sharedAtlas: atlas,
    capture(t) {
      targets = t;
    },
    shadowProbe: reference
      ? () => (probe = { code: dense, bindings: [0, 1, 7, 8, 9, 14, 15, 16, 21, 22, 23, 24], samples: 0 })
      : undefined,
    transformShader(code) {
      if (reference) return replaceOne(code, 'var valid=f.gi.y!=0u', 'var valid=false && f.gi.y!=0u');
      if (mode === 'swept') return sweptOnly(code);
      return mode === 'crossing' ? code : shadowFeedback(code, mode);
    },
  });
  const { device } = renderer;
  const staging = device.createBuffer({
    size: plane * (reference ? 3 : 1),
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  async function capture(id, frame) {
    const enc = device.createCommandEncoder();
    // The first geometry plane drives shadow reconstruction. Read the same
    // position, its blocked share and the resolved display before shutter blur.
    const indices = reference ? [7, 0, 4] : [7];
    for (const [k, index] of indices.entries())
      enc.copyTextureToBuffer(
        { texture: targets[index], origin },
        { buffer: staging, offset: k * plane, bytesPerRow: cropWidth * 8 },
        [cropWidth, cropHeight],
      );
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const data = new Float16Array(staging.getMappedRange());
    if ([0, 12, 24, 32, 40].includes(frame)) {
      const bytes = Buffer.alloc(3 * pixels);
      for (let j = 0; j < pixels; j++)
        for (let c = 0; c < 3; c++)
          bytes[j * 3 + c] = Math.round(255 * Math.max(0, Math.min(1, data[j * 4 + c])));
      crops.push({ path: dir + '/' + id + '-' + frame + '-' + mode + '.png', bytes });
    }
    const luma = new Float32Array(pixels);
    for (let j = 0; j < pixels; j++) {
      const k = 4 * j;
      luma[j] = 255 * (0.2126 * data[k] + 0.7152 * data[k + 1] + 0.0722 * data[k + 2]);
    }
    if (!reference) {
      staging.unmap();
      return luma;
    }
    const wood = new Uint8Array(pixels);
    const shadow = new Float32Array(pixels).fill(-1);
    for (let j = 0; j < pixels; j++) {
      const k = 4 * (pixels + j);
      wood[j] =
        data[k + 3] === 2 && Math.abs(data[k + 1] + 0.349) < 0.03 && Math.abs(data[k + 2] - 4.77) < 0.42;
    }
    for (let j = cropWidth + 1; j < pixels - cropWidth - 1; j++) {
      if (!wood[j] || j % cropWidth === 0 || j % cropWidth === cropWidth - 1) continue;
      let interior = true;
      for (let k = j - cropWidth; k <= j + cropWidth; k += cropWidth)
        if (!wood[k - 1] || !wood[k] || !wood[k + 1]) interior = false;
      if (interior) shadow[j] = data[8 * pixels + j * 4 + 3];
    }
    staging.unmap();
    return { luma, shadow };
  }
  return async ({ id, dx }) => {
    renderer.restart();
    game.reset();
    game.eye.set(game.groups[id].home.x + dx / 2, 0.278, 3.65);
    game.pitch = 0.52;
    game.update(0, width / height);
    game.frame.set([width, height], 68);
    const slot = id * 20 + 12;
    const start = game.transforms[slot];
    const frames = [];
    for (let i = 1 - warmup; i <= motion + tail; i++) {
      game.frame[67] = (warmup + i) / 60;
      game.transforms[slot] = start + dx * Math.min(1, Math.max(0, i / motion));
      if (probe) probe.samples = i > -lead ? grid : 0;
      renderer.draw(game.frame, game.transforms);
      if (i > -lead) frames.push(await capture(id, i));
      else if (i % 6 === 0) await device.queue.onSubmittedWorkDone();
    }
    return frames;
  };
}

try {
  for (const mode of ['reference', 'baseline', variant]) controls.push(await setup(mode));
  for (const item of cases) {
    const reference = await controls[0](item);
    const baseline = trailScore(reference, await controls[1](item));
    const candidate = trailScore(reference, await controls[2](item));
    const pass = passesTrailCheck(baseline, candidate, item.bottle);
    report.cases.push({ ...item, baseline, candidate, pass });
    console.log(item.id, 'moving RMS', baseline.moving.rms, candidate.moving.rms, 'pass', pass);
    writeFileSync(dir + '/trail.json', JSON.stringify(report, null, 2) + '\n');
  }
} finally {
  atlas.device?.destroy();
}
execFileSync(
  python,
  [
    '-c',
    `import sys
from PIL import Image
w,h=map(int,sys.argv[1:3])
for path in sys.argv[3:]:
    Image.frombytes('RGB',(w,h),sys.stdin.buffer.read(w*h*3)).save(path)`,
    String(cropWidth),
    String(cropHeight),
    ...crops.map((crop) => crop.path),
  ],
  { input: Buffer.concat(crops.map((crop) => crop.bytes)) },
);
process.exit(report.cases.every((row) => row.pass) ? 0 : 1);

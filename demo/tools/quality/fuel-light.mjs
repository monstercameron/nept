// Run from demo/ with node tools/quality/fuel-light.mjs.
// Hold one impact, including the flame sprites, fixed in a blackout.
// Measure opaque surfaces in linear HDR before bloom or temporal filtering.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { InteractiveRange } from '../../src/range/gameplay.js';
import { Transients } from '../../src/range/transients.js';
import { assets, openRange, python } from '../range-native.mjs';

const width = 960,
  height = 540,
  pixels = width * height;
const dir = '.research/range-quality/fuel-light';
mkdirSync(dir, { recursive: true });
const game = new InteractiveRange(assets);
const tank = game.groups[16];
let seed = 17;
Math.random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 2 ** 32;
game.clock = 2;
game.drawWeapon = false;
game.eye.set(2.3, 0.32, 2.7);
function lookAtTank() {
  const dirToTank = tank.center.clone().sub(game.eye).normalize();
  game.yaw = Math.atan2(dirToTank.x, dirToTank.z);
  game.pitch = -Math.asin(dirToTank.y);
  game.update(0, width / height);
}
lookAtTank();
game.spread = 0;
const shot = game.shoot();
for (let i = 0; i < 29; i++) game.update(1 / 60, width / height);
assert.equal(shot.group?.id, tank.id);
assert(tank.jet && !game.blast && !game.frame[70]);
// A higher side view exposes the shadow behind the cylinder.
game.eye.set(3.9, 0.68, 4.35);
lookAtTank();
game.frame.set([width, height], 68);
game.frame[75] = 4095;
game.frame[76] = 0;
const fx = game.fx.filter((bit) => bit.kind === 8);
assert(fx.length > 0);
const packed = new Transients();
const records = packed.pack(game.frame, game.poses, { fx, groups: game.groups });
assert.equal(packed.lights, 1);
const light = new Vector3().fromArray(records);
const reach = records[3];
let targets;
const { renderer, output } = await openRange(width, height, {
  articulated: true,
  capture(t) {
    targets = t;
  },
});
const { device } = renderer;
const bytes = pixels * 8;
const read = device.createBuffer({
  size: bytes * 2 + pixels * 4,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});

async function capture(name, lit, bounce) {
  renderer.setBounceMode(bounce ? 'full' : 'direct');
  renderer.restart();
  const input = { fx, groups: lit ? game.groups : [] };
  for (let i = 0; i < 24; i++) {
    renderer.draw(game.frame, game.transforms, 0, input);
    if (i % 6 === 5) await device.queue.onSubmittedWorkDone();
  }
  const enc = device.createCommandEncoder();
  // First coverage plane. G-buffer position.w contains the group ID plus one.
  for (const [i, texture] of [targets[0], targets[5], output].entries()) {
    enc.copyTextureToBuffer(
      { texture },
      { buffer: read, offset: i * bytes, bytesPerRow: width * (i === 2 ? 4 : 8) },
      [width, height],
    );
  }
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const raw = read.getMappedRange().slice(0);
  read.unmap();
  const rgb = new Uint8Array(raw, bytes * 2);
  execFileSync(
    python,
    [
      '-c',
      `
import sys
from PIL import Image
im=Image.frombytes('RGBA',(${width},${height}),sys.stdin.buffer.read(),'raw','${output.format.startsWith('bgra') ? 'BGRA' : 'RGBA'}')
im.convert('RGB').save('${dir}/${name}.png')
`,
    ],
    { input: rgb },
  );
  return { position: new Float16Array(raw, 0, 4 * pixels), color: new Float16Array(raw, bytes, 4 * pixels) };
}

try {
  const off = await capture('unlit', false, false);
  const on = await capture('direct', true, false);
  const fullOff = await capture('baseline', false, true);
  const full = await capture('bounce', true, true);
  const p = new Vector3();
  const delta = new Vector3();
  const vertical = new Vector3(0, 1, 0);
  let nearby = 0,
    warm = 0,
    far = 0,
    farPeak = 0,
    reflected = 0;
  let blocked = 0,
    leaks = 0;
  for (let i = 0; i < 4 * pixels; i += 4) {
    const id = off.position[i + 3] - 1;
    if (id < 1 || id === tank.id) continue;
    p.fromArray(off.position, i);
    const d = delta.subVectors(p, light).length();
    const red = on.color[i] - off.color[i];
    const blue = on.color[i + 2] - off.color[i + 2];
    const indirect = full.color[i] - fullOff.color[i] - red;
    assert(Number.isFinite(red + blue + indirect));
    if (d > reach + 0.01) {
      far++;
      farPeak = Math.max(farPeak, Math.abs(red), Math.abs(blue));
    }
    if (d > 1.2 || d < 0.05) continue;
    nearby++;
    if (red > 0.01 && red > blue * 2) warm++;
    if (indirect > 0.001) reflected++;
    // Independently raycast the tank. Sample around the central ray
    // to exclude the deliberately filtered shadow boundary.
    const ray = game.ray;
    ray.far = d - 0.025;
    const axis = delta.normalize();
    const hits = (v) => {
      ray.set(light, v);
      return ray.intersectObject(tank.node, false).length > 0;
    };
    if (!hits(axis)) continue;
    const right = new Vector3().crossVectors(axis, vertical).normalize();
    const up = new Vector3().crossVectors(axis, right);
    if (
      ![right, up].every((v) =>
        [-0.08, 0.08].every((k) => hits(axis.clone().addScaledVector(v, k).normalize())),
      )
    )
      continue;
    blocked++;
    if (red > 0.005) leaks++;
  }
  const result = { width, height, nearby, warm, reflected, far, farPeak, blocked, leaks };
  console.log(JSON.stringify(result));
  writeFileSync(dir + '/metrics.json', JSON.stringify(result, null, 2) + '\n');
  assert(warm > 100, 'The nearby receivers did not pick up warm light');
  assert(reflected > 100, 'No additional indirect light reached nearby receivers');
  assert(far > 1000 && farPeak < 0.001, 'The direct source exceeded its finite reach');
  assert(blocked > 50 && leaks < 0.05 * blocked, 'Missing or leaking cylinder shadow');
} finally {
  read.destroy();
  device.destroy();
}

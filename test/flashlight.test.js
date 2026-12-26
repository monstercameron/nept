import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { flashlightPose } from '../src/range/flashlight.js';
import { InteractiveRange } from '../src/range/gameplay.js';
import { RangeTour } from '../src/range/tour.js';

const file = (name) => readFileSync(new URL('../public/range/' + name, import.meta.url));
const assets = { data: JSON.parse(file('scene.json')), mesh: file('mesh.bin').buffer };
const poses = new Float32Array(file('poses.bin').buffer);

test('flashlight follows the animated gun with an orthogonal beam basis and respects the tour override', () => {
  const game = new InteractiveRange(assets);
  const tour = new RangeTour(game, 23);
  tour.flashlightOverride = true;
  const params = new Float32Array(12);
  const lens = new Vector3();
  for (let i = 0; i < 90; i++) {
    tour.step(1 / 60, 16 / 9);
    flashlightPose(game.frame, poses, params, 0);
    const axis = new Vector3().fromArray(params, 4);
    const right = new Vector3().fromArray(params, 8);
    assert.equal(params[3], 1);
    assert.ok(params.every(Number.isFinite));
    assert.ok(Math.abs(axis.length() - 1) < 1e-5);
    assert.ok(Math.abs(right.length() - 1) < 1e-5);
    assert.ok(Math.abs(axis.dot(right)) < 1e-5);
    if (!i) lens.fromArray(params);
  }
  assert.ok(lens.distanceTo(new Vector3().fromArray(params)) > 0.01);
  tour.restart();
  tour.step(0, 16 / 9);
  flashlightPose(game.frame, poses, params, 0);
  assert.equal(params[3], 0);
});
test('NeDO checkpoint matches the declared header, body size and architecture', () => {
  const manifest = JSON.parse(file('nedo/manifest.json'));
  const record = Object.values(manifest.weights).find((x) => x.file === manifest.default_weights);
  const bytes = file('nedo/' + record.file);
  assert.equal(bytes.length, record.total_bytes);
  assert.equal(bytes.subarray(0, 4).toString(), 'NEDO');
  assert.equal(bytes.readUInt32LE(4), 2);
  assert.equal(bytes.readUInt32LE(8), record.width);
  assert.equal(bytes.readUInt32LE(12), record.depth);
  assert.equal(bytes.readUInt32LE(24), record.body_u32_count);
  assert.equal(bytes.length, 32 + record.body_u32_count * 4);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Shoothouse } from '../src/range/simulation.js';

const load = (name) => readFileSync(new URL('../public/range/' + name, import.meta.url));
const assets = { data: JSON.parse(load('scene.json')), mesh: load('mesh.bin').buffer };
const game = new Shoothouse(assets);
const dt = 1 / 60;
test('idle blends through the last key at any display rate', () => {
  const { joints, clips } = assets.data;
  const [start, count, fps] = clips[0];
  for (const rate of [30, 60, 120, 144]) {
    game.reset();
    for (let i = 0; i <= rate * 4; i++) {
      game.clock = i / rate;
      game.update(0, 16 / 9);
      const phase = (game.clock * fps) % count;
      const [a, b, w] = game.frame.subarray(72, 75);
      assert.equal(a, (start + Math.floor(phase)) * joints);
      assert.equal(b, (start + ((Math.floor(phase) + 1) % count)) * joints);
      assert.ok(Math.abs(w - (phase % 1)) < 1e-6);
    }
  }
  game.reset();
});
test('walk sway eases to rest and follows travel instead of input into a closed wall', () => {
  const walk = new Set(['KeyW']),
    stop = new Set();
  game.reset();
  for (let i = 0; i < 30; i++) game.move(dt, walk);
  assert.ok(game.stride > 0.99);
  const phase = game.walk;
  game.move(dt, stop);
  assert.ok(game.stride > 0.7 && game.stride < 1);
  assert.equal(game.walk, phase);
  for (let i = 0; i < 40; i++) game.move(dt, stop);
  assert.ok(game.stride < 0.001);
  game.reset();
  assert.equal(game.stride, 0);
  game.eye.z = -2.65;
  game.move(dt, new Set(['KeyS']));
  assert.equal(game.walk, 0);
  assert.equal(game.stride, 0);
});

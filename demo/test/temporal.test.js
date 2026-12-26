import test from 'node:test';
import assert from 'node:assert/strict';
import { temporalSettings } from '../src/temporal.js';

const options = { mode: 0, layer: 0, filter: 2 };
test('subpixel pattern is centered, repeats, and tracks the last rendered sample', () => {
  let previous = [0, 0];
  const points = [];
  for (let i = 0; i < 8; i++) {
    const { level, jitter } = temporalSettings(options, i, false, previous);
    assert.equal(level, 2);
    const sample = jitter.slice(0, 2);
    assert.deepEqual(jitter.slice(2), i ? previous : sample);
    assert.ok(sample.every((x) => Math.abs(x) < 0.5));
    points.push(sample);
    previous = sample;
  }
  for (let axis = 0; axis < 2; axis++) {
    assert.equal(new Set(points.map((p) => p[axis])).size, 8);
    assert.equal(
      points.reduce((s, p) => s + p[axis], 0),
      0,
    );
  }
  assert.deepEqual(temporalSettings(options, 8).jitter.slice(0, 2), points[0]);
  assert.deepEqual(temporalSettings(options, 8, true, previous).jitter, [0, 0, ...previous]);
  assert.deepEqual(temporalSettings(options, 9, false, [0, 0]).jitter, [...points[1], 0, 0]);
  const moving = temporalSettings(options, 9, false, previous, true);
  assert.deepEqual(moving.jitter.slice(2), previous);
  assert.ok(moving.jitter.slice(0, 2).every((x) => Math.abs(x) < 0.13));
});

test('reference, diagnostic views and off have no subpixel offsets', () => {
  for (const overrides of [{ mode: 4 }, { layer: 1 }, { layer: 2 }, { layer: 3 }, { filter: 0 }]) {
    assert.deepEqual(temporalSettings({ ...options, ...overrides }, 4, false, [0.25, 0.25]), {
      level: 0,
      jitter: [0, 0, 0, 0],
    });
  }
  for (const mode of [0, 1, 2, 3]) {
    for (const filter of [1, 2])
      assert.equal(temporalSettings({ ...options, mode, filter }, 3).level, filter);
  }
});

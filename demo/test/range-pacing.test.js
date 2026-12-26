import { test } from 'node:test';
import assert from 'node:assert/strict';
import { FramePacer, frameMs, targetHz, shutterScale, advanceRange } from '../src/range/performance.js';

test('a minute of refresh callbacks produces 1800 frames and fixed simulation time', () => {
  for (const hz of [30, 50, 60, 72, 75, 90, 100, 120, 144, 165, 240]) {
    const pacer = new FramePacer();
    const frames = [];
    for (let i = 0; i < hz * 60; i++) {
      const dt = pacer.take(Math.round((i * 10000) / hz) / 10);
      if (dt !== null) frames.push(dt);
    }
    assert.equal(frames.length, 1800, 'refresh ' + hz);
    assert.equal(frames[0], 0);
    assert.ok(frames.slice(1).every((dt) => dt === 1 / targetHz));
  }
});

test('full speed tracks the display without speeding up the tour or stretching the shutter', () => {
  for (const hz of [30, 60, 75, 120, 144, 240]) {
    const p = new FramePacer(true);
    let time = 0;
    const tour = {
      step(dt) {
        assert.ok(dt >= 0 && dt <= 1 / 60 + 1e-7);
        time += dt;
      },
    };
    for (let i = 0; i <= hz * 60; i++) {
      const dt = p.take((i * 1000) / hz);
      assert.notEqual(dt, null);
      if (i) assert.equal(shutterScale(dt, true), 0.5);
      advanceRange(null, tour, dt, 16 / 9);
    }
    assert.ok(Math.abs(time - 60) < 1e-7);
  }
});

test('unlocked frames discard a long pause and can switch back to the 30 Hz cap', () => {
  const p = new FramePacer(true);
  assert.equal(p.take(15), 0);
  assert.equal(p.take(15), null);
  assert.equal(p.take(1015), 0.1);
  p.unlocked = false;
  p.reset();
  assert.equal(p.take(2000), 0);
  assert.equal(p.take(2016), null);
  assert.equal(p.take(2034), 1 / 30);
  assert.equal(shutterScale(0.2, true), 0);
});

test('a slow frame skips missed slots and a reset drops old timing', () => {
  const p = new FramePacer();
  assert.equal(p.take(0), 0);
  assert.equal(p.take(12), null);
  assert.equal(p.take(2 * frameMs), 2 / targetHz);
  assert.equal(p.take(2 * frameMs + 0.1), null);
  assert.equal(p.take(1000), 0.1);
  assert.equal(p.take(1001), null);
  p.reset();
  assert.equal(p.take(2000), 0);
  assert.equal(p.take(2001), null);
});
test('180 degree shutter scales velocity to 1/60 second and cuts stale history', () => {
  assert.equal(shutterScale(1 / 30), 0.5);
  assert.equal(shutterScale(1 / 60), 1);
  assert.equal(shutterScale(1 / 15), 0.25);
  for (const dt of [0, -1, 0.2, NaN]) assert.equal(shutterScale(dt), 0);
});
test('interactive input and the tour both advance twice per displayed frame', () => {
  const moves = [],
    steps = [],
    tour = [];
  const game = { move: (dt) => moves.push(dt), update: (dt) => steps.push(dt) };
  advanceRange(game, null, 1 / 30, 16 / 9, new Set(), false);
  advanceRange(game, { step: (dt) => tour.push(dt) }, 1 / 30, 16 / 9);
  assert.deepEqual(steps, [1 / 60, 1 / 60]);
  assert.deepEqual(moves, steps);
  assert.deepEqual(tour, steps);
});

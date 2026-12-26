import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { shadowFeedback } from '../tools/quality/shadow-feedback.mjs';
import { lead, motion, tail, trailScore, passesTrailCheck } from '../tools/quality/shadow-trail-score.mjs';

test('the assessment and timing arms change only one display feedback expression', () => {
  const code = readFileSync(new URL('../src/range/resolve.wgsl', import.meta.url), 'utf8');
  const base = shadowFeedback(code, 'baseline');
  const trial = shadowFeedback(code, 'candidate');
  assert.notEqual(base, trial);
  assert.equal(shadowFeedback(trial, 'baseline'), base);
  assert.equal(shadowFeedback(base, 'candidate'), trial);
  assert.throws(() => shadowFeedback(code + code, 'candidate'));
  assert.throws(() => shadowFeedback('', 'baseline'));
  assert.throws(() => shadowFeedback(code, 'unknown'));
});

function fixture() {
  const reference = Array.from({ length: lead + motion + tail }, (_, i) => ({
    shadow: i < lead ? [0.5, 0, 0, -1] : [0, 0.5, 0, 1],
    luma: [20, 40, 30, 0],
  }));
  const replay = reference.map((_, i) => [23, 36, 30 + (i % 2), 300]);
  return { reference, replay };
}

test('score only visible wood and separate the two shadow directions from unchanged regions', () => {
  const { reference, replay } = fixture();
  replay[lead + motion + 7][0] = 20;
  const scores = trailScore(reference, replay);
  assert.equal(scores.footprint, 2);
  assert.equal(scores.steadyPixels, 1);
  assert.deepEqual(scores.lit, { samples: lead, rms: 3 });
  assert.deepEqual(scores.dark, { samples: lead, rms: 4 });
  assert.equal(scores.moving.rms, Math.sqrt(12.5));
  assert.equal(scores.after8.rms, Math.sqrt(8));
  assert.equal(scores.after16.rms, Math.sqrt(12.5));
  assert.equal(scores.steady.rms, 1);
  assert.throws(() => passesTrailCheck(scores, scores, true), /Insufficient/);
});

test('a missing shadow direction or missing frame cannot pass', () => {
  const { reference, replay } = fixture();
  assert.throws(() => trailScore(reference, replay.slice(1)));
  for (const row of reference) row.shadow[0] = -1;
  assert.throws(() => trailScore(reference, replay), /Missing coverage for lit/);
});

test('a sharper result must still preserve stationary wood and recover after the slide', () => {
  const { reference, replay } = fixture();
  const base = trailScore(reference, replay);
  for (const key of ['lit', 'dark', 'moving', 'after8', 'after16', 'steady']) base[key].samples = 200;
  const trial = structuredClone(base);
  assert(!passesTrailCheck(base, trial, true));
  assert(passesTrailCheck(base, trial, false));
  trial.moving.rms *= 0.5;
  assert(passesTrailCheck(base, trial, true));
  trial.steady.rms += 0.11;
  assert(!passesTrailCheck(base, trial, true));
  trial.steady.rms = 0;
  trial.after8.rms += 0.01;
  assert(!passesTrailCheck(base, trial, true));
});

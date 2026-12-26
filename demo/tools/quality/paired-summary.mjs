// Summarize alternating render blocks. Do not mix readback and timing,
// or compare raw times between runs that experienced different GPU load.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

function mean(v) {
  return v.reduce((a, b) => a + b, 0) / v.length;
}

function stats(values) {
  const sorted = values.slice().sort((a, b) => a - b);
  const quantile = (p) => sorted[Math.floor(p * (sorted.length - 1))];
  return { mean: mean(values), median: quantile(0.5), p95: quantile(0.95) };
}

// Final displayed RGB differences between two live renderers. Neither is a
// ground truth. Ignore alpha and accept either RGBA or BGRA on both sides.
export function displayDifference(a, b) {
  assert(a.length === b.length && a.length && a.length % 4 === 0);
  let sum = 0,
    squares = 0,
    over8 = 0;
  for (let i = 0; i < a.length; i += 4) {
    const r = Math.abs(a[i] - b[i]);
    const g = Math.abs(a[i + 1] - b[i + 1]);
    const blue = Math.abs(a[i + 2] - b[i + 2]);
    sum += r + g + blue;
    squares += r * r + g * g + blue * blue;
    if (Math.max(r, g, blue) > 8) over8++;
  }
  const n = a.length / 4;
  return { mae: sum / (3 * n), mse: squares / (3 * n), over8: over8 / n };
}

// A successful readback run contains one index per compared frame. Rebuild
// the expected set from the recorded events so dropped images cannot pass.
export function verifyCoverage(meta, data) {
  assert.equal(meta.verify, true);
  const [base, trial] = Object.keys(data);
  assert.equal(base, 'learned');
  assert.equal(Object.keys(data).length, 2);
  assert.equal(data[base].length, meta.frames);
  assert.equal(data[trial].length, meta.frames);
  const expected = [];
  let switches = 0,
    flashFrames = 0;
  for (const [i, row] of data[base].entries()) {
    assert.equal(row.time, i / 60);
    for (const key of ['time', 'mask', 'switched', 'lamp', 'flash'])
      assert(key in row && row[key] === data[trial][i][key], 'Different state at ' + i);
    const switched = row.mask !== (data[base][i - 1]?.mask ?? 0);
    assert.equal(switched, row.switched);
    if (switched) switches++;
    if (row.flash > 0) flashFrames++;
    if ([0, 13, 26, 39, 52, 59].includes(i % 60) || switched || row.flash > 0) expected.push(i);
  }
  assert.deepEqual(meta.checked, expected, 'Incomplete pixel comparison');
  const { width, height, frames, shots, seed, sharedAtlas, createTrialFirst, reverse } = meta;
  const differences = {};
  if (trial.startsWith('range-')) {
    assert.equal(meta.runs[base].nedoIterations, 2);
    assert.equal(meta.runs[trial].nedoIterations, ['range-repeat', 'range-half'].includes(trial) ? 2 : 0);
    assert.deepEqual(
      meta.differences.map((row) => row.frame),
      expected,
    );
    const average = (key) =>
      mean(
        meta.differences.map((row) => {
          assert(Number.isFinite(row[key]) && row[key] >= 0);
          return row[key];
        }),
      );
    Object.assign(differences, {
      comparedFrames: expected.length,
      meanAbsoluteRGB: average('mae'),
      rmsRGB: Math.sqrt(average('mse')),
      percentPixelsOver8: 100 * average('over8'),
      worstFrame: meta.differences.reduce((a, b) => (a.mse >= b.mse ? a : b)),
    });
  } else differences.exactRgbaFrames = expected.length;
  return {
    width,
    height,
    frames,
    shots,
    seed,
    sharedAtlas,
    createTrialFirst,
    reverse,
    trial,
    switches,
    flashFrames,
    ...differences,
  };
}

export function summarize(meta, data) {
  const { frames, blockFrames, excludedBlocks, verify, reverse } = meta;
  assert.equal(verify, false, 'Need a timing run without pixel readback');
  assert.equal(typeof reverse, 'boolean');
  assert.equal(blockFrames, 60);
  assert.equal(excludedBlocks, 1);
  assert(frames >= 180 && frames % blockFrames === 0);
  const [base, trial] = Object.keys(data);
  assert.equal(base, 'learned');
  assert.equal(Object.keys(data).length, 2);
  const keys = ['total', 'gather', 'trace'];
  if (trial === 'shadow-trail' || trial === 'shadow-repeat') keys.push('temporal');
  if (trial.startsWith('range-')) {
    assert.equal(meta.runs[base].nedoIterations, 2);
    assert.equal(meta.runs[trial].nedoIterations, ['range-repeat', 'range-half'].includes(trial) ? 2 : 0);
    keys.push('cloth', 'estimate', 'reconstruct', 'temporal');
  }
  if (trial === 'shadow-cross') keys.push('reconstruct', 'temporal');
  for (const mode of [base, trial]) {
    assert.equal(data[mode].length, frames);
    assert.equal(meta.runs[mode].blocks.length, frames / blockFrames);
    assert(meta.runs[mode].blocks.every((x) => Number.isFinite(x) && x > 0));
    for (const [i, row] of data[mode].entries()) {
      assert.equal(row.time, i / 60);
      for (const key of ['mask', 'switched', 'lamp', 'flash']) {
        assert(key in row && row[key] === data[base][i][key], 'Different state at ' + i);
      }
      for (const key of keys) {
        assert(Number.isFinite(row[key]) && row[key] >= 0 && row.total > 0, 'Invalid timing at ' + i);
      }
    }
  }
  const result = {
    width: meta.width,
    height: meta.height,
    seed: meta.seed,
    shots: meta.shots,
    trial,
    reverse,
    stationary: meta.stationary,
    sharedAtlas: meta.sharedAtlas ?? false,
    createTrialFirst: meta.createTrialFirst ?? false,
    measuredFrames: frames - blockFrames,
    setupMs: meta.runs[trial].setupMs,
  };
  if (trial.startsWith('range-'))
    result.nedoIterations = {
      base: meta.runs[base].nedoIterations,
      candidate: meta.runs[trial].nedoIterations,
    };
  for (const key of keys) {
    const a = data[base].slice(blockFrames).map((r) => r[key]);
    const b = data[trial].slice(blockFrames).map((r) => r[key]);
    const delta = [];
    for (let i = 0; i < a.length; i += blockFrames) {
      delta.push(mean(b.slice(i, i + blockFrames)) - mean(a.slice(i, i + blockFrames)));
    }
    // First retained block has the opposite order from discarded block 0.
    const first = delta.filter((_, i) => Boolean(i % 2) === reverse);
    const second = delta.filter((_, i) => Boolean(i % 2) !== reverse);
    result[key] = {
      base: stats(a),
      candidate: stats(b),
      deltaMs: mean(delta),
      candidateFirstMs: mean(first),
      candidateSecondMs: mean(second),
      balancedDeltaMs: (mean(first) + mean(second)) / 2,
      fasterBlocks: delta.filter((x) => x < 0).length,
      blocks: delta.length,
    };
  }
  const fps = (mode) => (1000 * blockFrames) / mean(meta.runs[mode].blocks.slice(excludedBlocks));
  result.renderFps = { base: fps(base), candidate: fps(trial) };
  // Capture stalls between submitted frames. Include every block in elapsed
  // throughput even when it contains a long wait outside GPU timestamps.
  const gap = (mode) =>
    stats(
      meta.runs[mode].blocks.slice(excludedBlocks).map((ms, i) => {
        const start = (i + excludedBlocks) * blockFrames;
        return ms - data[mode].slice(start, start + blockFrames).reduce((s, r) => s + r.total, 0);
      }),
    );
  result.outsideGpuMsPerBlock = { base: gap(base), candidate: gap(trial) };
  return result;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const tags = process.argv.slice(2);
  assert(tags.length, 'Pass one or more paired.mjs tags');
  const rows = tags.map((tag) => {
    const load = (file) => JSON.parse(readFileSync(resolve('.research/range-quality', tag, file), 'utf8'));
    const meta = load('paired.json');
    const data = Object.fromEntries(
      Object.keys(meta.runs).map((mode) => [mode, load(mode + '/frames.json')]),
    );
    return { tag, ...(meta.verify ? verifyCoverage(meta, data) : summarize(meta, data)) };
  });
  console.log(JSON.stringify(rows, null, 2));
}

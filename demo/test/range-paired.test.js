import assert from 'node:assert/strict';
import test from 'node:test';
import { summarize, verifyCoverage } from '../tools/quality/paired-summary.mjs';

function fixture() {
  const meta = {
    frames: 240,
    blockFrames: 60,
    excludedBlocks: 1,
    reverse: false,
    verify: false,
    runs: { learned: { blocks: [1, 600, 600, 600] }, direction: { blocks: [90, 540, 540, 540] } },
  };
  const rows = (times) =>
    Array.from({ length: 240 }, (_, i) => ({
      time: i / 60,
      mask: 0,
      switched: false,
      lamp: 0,
      flash: 0,
      gather: 2,
      trace: 1,
      total: times[Math.floor(i / 60)],
    }));
  return { meta, data: { learned: rows([1, 10, 10, 10]), direction: rows([90, 8, 11, 8]) } };
}

test('paired traversal summary excludes both warmups and balances the order of odd retained blocks', () => {
  const { meta, data } = fixture();
  const row = summarize(meta, data);
  assert.equal(row.measuredFrames, 180);
  assert.equal(row.total.deltaMs, -1);
  assert.equal(row.total.balancedDeltaMs, -0.5);
  assert.equal(row.total.fasterBlocks, 2);
  assert.equal(row.total.candidateFirstMs, -2);
  assert.equal(row.total.candidateSecondMs, 1);
  assert.equal(row.total.candidate.p95, 11);
  assert.equal(row.renderFps.base, 100);
  assert.equal(row.outsideGpuMsPerBlock.base.mean, 0);
  assert.equal(row.sharedAtlas, false);
  meta.createTrialFirst = true;
  meta.sharedAtlas = true;
  meta.runs.direction.blocks[2] = 1200;
  const stalled = summarize(meta, data);
  assert.equal(stalled.outsideGpuMsPerBlock.candidate.mean, 220);
  assert.equal(stalled.total.deltaMs, row.total.deltaMs);
  assert(stalled.renderFps.candidate < row.renderFps.candidate);
  assert(stalled.createTrialFirst && stalled.sharedAtlas);
  meta.reverse = true;
  assert.equal(summarize(meta, data).total.candidateFirstMs, 1);
});

test('reject readback timings, missing frame data, invalid timestamps and different light states', () => {
  const { meta, data } = fixture();
  assert.throws(() => summarize({ ...meta, verify: true }, data), /readback/);
  data.direction[105].flash = 1;
  assert.throws(() => summarize(meta, data), /Different state/);
  data.direction[105].flash = 0;
  data.direction[106].total = NaN;
  assert.throws(() => summarize(meta, data), /Invalid timing/);
  data.direction.pop();
  assert.throws(() => summarize(meta, data));
});

test('shadow comparisons must include temporal pass timing for each frame', () => {
  const { meta, data } = fixture();
  meta.runs = { learned: meta.runs.learned, 'shadow-trail': meta.runs.direction };
  const pair = { learned: data.learned, 'shadow-trail': data.direction };
  assert.throws(() => summarize(meta, pair), /Invalid timing/);
  for (const row of data.learned) row.temporal = 1;
  for (const row of data.direction) row.temporal = 1.25;
  assert.equal(summarize(meta, pair).temporal.balancedDeltaMs, 0.25);
});

test('pixel reports require regular samples, flashes and every light switch, without timings', () => {
  const { meta, data } = fixture();
  meta.verify = true;
  for (const rows of Object.values(data)) {
    rows[9].flash = 1;
    rows[10].switched = true;
    for (const row of rows.slice(10)) row.mask = 3;
  }
  meta.checked = [0, 60, 120, 180].flatMap((i) => [0, 13, 26, 39, 52, 59].map((j) => i + j));
  assert.throws(() => verifyCoverage(meta, data), /Incomplete/);
  meta.checked.splice(1, 0, 9, 10);
  const row = verifyCoverage(meta, data);
  assert.equal(row.exactRgbaFrames, 26);
  assert.equal(row.switches, 1);
  assert.equal(row.flashFrames, 1);
  assert(!('renderFps' in row));
});

test('shadow crossing requires both reconstruction and display timings', () => {
  const { meta, data } = fixture();
  meta.runs = { learned: meta.runs.learned, 'shadow-cross': meta.runs.direction };
  const pair = { learned: data.learned, 'shadow-cross': data.direction };
  for (const row of [...data.learned, ...data.direction]) row.temporal = 1;
  assert.throws(() => summarize(meta, pair), /Invalid timing/);
  for (const row of data.learned) row.reconstruct = 0.8;
  for (const row of data.direction) row.reconstruct = 1.05;
  assert(Math.abs(summarize(meta, pair).reconstruct.balancedDeltaMs - 0.25) < 1e-6);
});

test('current non-neural timings require classical fabric and all affected pass timings', () => {
  const { meta, data } = fixture();
  const name = 'range-fixed';
  meta.runs = {
    learned: { ...meta.runs.learned, nedoIterations: 2 },
    [name]: { ...meta.runs.direction, nedoIterations: 2 },
  };
  const pair = { learned: data.learned, [name]: data.direction };
  for (const row of [...data.learned, ...data.direction])
    Object.assign(row, { estimate: 0.2, temporal: 1, reconstruct: 0.8, cloth: 0.5 });
  assert.throws(() => summarize(meta, pair));
  meta.runs[name].nedoIterations = 0;
  assert.equal(summarize(meta, pair).cloth.balancedDeltaMs, 0);
  delete data.direction[80].cloth;
  assert.throws(() => summarize(meta, pair), /Invalid timing/);
});

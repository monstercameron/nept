import assert from 'node:assert/strict';
import test from 'node:test';
import { summarize } from '../tools/quality/paired-summary.mjs';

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

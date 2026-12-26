import test from 'node:test';
import { directHistory } from '../tools/quality/direct-history.mjs';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { testMasks, trainingMasks, transferShader, markRelit } from '../tools/quality/transfer.mjs';

test('training states exclude the evaluation masks and their complements', () => {
  const masks = trainingMasks();
  assert.equal(new Set(masks).size, 48);
  assert.deepEqual(masks, trainingMasks());
  for (const m of masks) {
    assert.ok(masks.includes(m ^ 4095));
    assert.ok(!testMasks.includes(m));
  }
  for (let i = 0; i < 12; i++) assert.ok(masks.includes(4095 ^ (1 << i)));
  assert.ok(masks.includes(0) && masks.includes(4095));
  assert.equal(new Set(testMasks).size, testMasks.length);
});
test('dense display replay flags large changes once without corrupting light shares', () => {
  const current = new Float32Array([1, 1, 1, 0.5, 0, 0, 0, 0.25, 0.501, 0.501, 0.501, 0.125]);
  const before = new Float32Array([0, 0, 0, 0.125, 1, 1, 1, 0.5, 0.5, 0.5, 0.5, 0.25]);
  const flagged = markRelit(before, current);
  assert.equal(flagged[3], -1.5);
  assert.equal(flagged[7], -1.25);
  assert.equal(flagged[11], 0.125);
  assert.equal(current[3], 0.5);
  assert.deepEqual(markRelit(current, current), current);
  assert.throws(() => markRelit(before.subarray(4), current), /matching/);
});

test('native response tables leave direct lighting and weapon transport live', () => {
  const src = readFileSync(new URL('../src/range/transport.wgsl', import.meta.url), 'utf8');
  for (const count of [13, 19]) {
    const code = transferShader(src, count);
    assert.ok(code.includes('if id==0u&&f.transportMode.x>0.'));
    assert.ok(code.includes('if mesh[i].p.w>0.'));
    assert.equal(code.includes('row+13u'), count === 19);
    assert.equal(code.slice(code.indexOf('fn estimate(')), src.slice(src.indexOf('fn estimate(')));
    assert.equal(code.slice(0, code.indexOf('fn gather(')), src.slice(0, src.indexOf('fn gather(')));
  }
  assert.throws(() => transferShader(src, 17), /coefficients/);
  assert.throws(() => transferShader(src.replace('let reset=', 'let modified='), 19), /layout/);
});

test('direct-light trials retain the geometry cursor and isolate partial outages', () => {
  const src = readFileSync(new URL('../src/range/transport.wgsl', import.meta.url), 'utf8');
  for (const mode of ['age', 'strata']) {
    const code = directHistory(src, mode);
    assert.ok(code.includes('encoded<1. && !first && !switched && !refresh'));
    assert.ok(code.includes('select(samples/256.,1.+light.a,screenShadow)'));
    assert.equal(code.includes('let ds=vec3f(0.,0.,.59);'), mode === 'strata');
    assert.equal(code.slice(code.indexOf('fn linkedEnergy')), src.slice(src.indexOf('fn linkedEnergy')));
  }
  assert.throws(() => directHistory(src, 'other'), /Unknown fixture/);
});

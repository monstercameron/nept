// CPU checks against the production sources: node --test test_sources.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { patch, probes, diffuseGain, gains, box } from './gpu.mjs';
import * as P from './points.mjs';
import { sets } from './data.mjs';
const source = (n) =>
  readFileSync(new URL('../../demo/src/range/' + n, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const transport = source('transport.wgsl');

test('probe edits match the renderer once and only once', () => {
  for (const name of Object.keys(probes)) assert.notEqual(patch(transport, name), transport);
});
test('exchange divides two links per pair by the pair count', () => {
  assert.match(source('lighting.wgsl'), new RegExp('diffuseGain=' + diffuseGain));
  assert(transport.includes('sum+=linkedEnergy(pair.xy,reset)+linkedEnergy(pair.zw,reset);'));
  assert(transport.includes('let indirect=diffuseGain*sum/f32(max(1u,count));'));
  assert(transport.includes('let count=min(u32(obs.pose.w),linkPairs);'));
  // Radiosity one on every link: the shader's arithmetic, then the per-ray form.
  for (const pairs of [1, 4, 12]) {
    let sum = 0;
    for (let j = 0; j < pairs; j++) sum += 1 + 1;
    assert.equal((diffuseGain * sum) / pairs, gains.live);
  }
});
test('teaching points are repeatable and stay in the box', () => {
  assert.deepEqual(P.air(50, 42), P.air(50, 42));
  assert.notDeepEqual(P.air(50, 42), P.air(50, 41));
  const a = P.air(500, 1);
  for (let i = 0; i < 500; i++)
    for (let k = 0; k < 3; k++) assert(a[i * 8 + k] >= Math.fround(box.lo[k]) && a[i * 8 + k] <= Math.fround(box.hi[k]));
  const g = P.probes();
  assert.equal(g.length, 32 * 8 * 64 * 6 * 8);
  assert.equal(g[6 * 8], Math.fround(box.lo[0] + (box.hi[0] - box.lo[0]) / 31)); // x is fastest
});
test('test seeds are never teaching seeds', () => {
  const seeds = Object.values(sets).map((s) => s[3]);
  assert.equal(new Set(seeds).size, seeds.length);
});

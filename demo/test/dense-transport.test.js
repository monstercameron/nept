import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { denseTransport } from '../tools/quality/dense-transport.mjs';
import { requireMatchingField, transportSettings } from '../tools/quality/transport-settings.mjs';
import { vertexAreas } from '../tools/quality/vertex-areas.mjs';

const source = readFileSync(new URL('../src/range/transport.wgsl', import.meta.url), 'utf8');

test('dense probe adapts the shipped graph and visits every active vertex', () => {
  const probe = denseTransport(source, 1234);
  assert.match(probe, /let job=gatherJob\(tid.x,step,false\)/);
  assert.match(probe, /referenceSalt=1234u/);
  assert.match(probe, /bitcast<vec3u>\(hit.bary\)/);
  assert.doesNotMatch(probe, /estimateHit\(|let compact=|let keep=/);
  for (const name of ['gather', 'exchange', 'estimate', 'linkedEnergy', 'referenceGather']) {
    assert.equal(probe.split('fn ' + name + '(').length, 2, name);
  }
  assert.equal(probe.slice(probe.indexOf('fn estimate(')), source.slice(source.indexOf('fn estimate(')));
});

test('offline component readouts preserve indirect history and reject unknown modes', () => {
  for (const field of ['outgoing', 'indirect']) {
    const code = denseTransport(source, 1, field);
    assert.ok(code.includes('historyOut[i]=diffuse;'));
    assert.ok(
      code.includes(
        field === 'indirect' ? 'bounce[i]=vec4f(diffuse.rgb,' : 'bounce[i]=vec4f(obs.direct.rgb+',
      ),
    );
  }
  assert.throws(() => denseTransport(source, 1, 'unknown'), /field/);
  assert.throws(() => denseTransport(source, 1, 'camera', 'unknown'), /primary/);
  const reflections = readFileSync(new URL('../src/range/reflections.wgsl', import.meta.url), 'utf8');
  const material = readFileSync(new URL('../src/range/range.wgsl', import.meta.url), 'utf8');
  const linear = denseTransport(material + source + reflections, 1, 'indirect', 'linear');
  assert.ok(linear.includes('return unpack4x8unorm(l.y).rgb*y;'));
  assert.ok(!linear.includes('|| !liveStrip(p) {return vec3f(0);}'));
  const fixed = denseTransport(source + reflections, 1, 'indirect', 'fixed');
  assert.ok(fixed.includes('if off<=4095u {return nearest;}'));
  assert.ok(fixed.includes('if !liveStrip(source) {y=vec3f(0);direct=vec3f(0);}'));
});

test('frozen reference caches static light only and restarts on a new pose', () => {
  const fast = denseTransport(source, 1, 'camera', 'live', true);
  assert.ok(fast.includes('const frozenFixtures=true;'));
  assert.ok(fast.includes('if f.gi.x==0u {'));
  assert.ok(fast.includes('min(y+(*sampled),vec3f(12))'));
  assert.ok(
    fast.indexOf('let hit=rangeHit(origin,dir,20.') <
      fast.indexOf('if frozenFixtures && step>0u && receiver'),
  );
  assert.ok(denseTransport(source, 1).includes('const frozenFixtures=false;'));
  assert.throws(() => denseTransport(source, 1, 'camera', 'fixed', true), /live lighting/);
});

test('probe rejects invalid seeds and incompatible shader layouts', () => {
  for (const value of [NaN, -1, Infinity, 0x100000000, 1.5]) {
    assert.throws(() => denseTransport(source, value), /salt/);
  }
  assert.throws(() => denseTransport(source.replace('linkPairs=12u', 'linkPairs=8u'), 1), /layout/);
  assert.throws(() => denseTransport(source.replace('fn linkedEnergy', 'fn renamed'), 1), /layout/);
});

test('surface weights account for shared vertices without double counting', () => {
  const data = new ArrayBuffer(5 * 48 + 6 * 4);
  const p = new Float32Array(data);
  p.set([3, 0, 0], 12);
  p.set([3, 2, 0], 24);
  p.set([0, 2, 0], 36);
  new Uint32Array(data, 5 * 48).set([0, 1, 2, 2, 3, 0]);
  assert.deepEqual([...vertexAreas(data, 5)], [2, 1, 2, 1, 0]);
});

test('replay requires the requested scene, mask, frame path and completed lighting', () => {
  const config = {
    ...transportSettings({ TRANSPORT_SCENE: 'range', TRANSPORT_OFF: '2730' }),
    meshHash: 'mesh',
  };
  const meta = { ...config, mode: 'dense-motion', path: 'walk', repeats: 96 };
  const load = (override) => requireMatchingField({ ...meta, ...override }, config, 'walk', 'dense-motion');
  assert.doesNotThrow(() => load({}));
  for (const change of [
    { primary: 'fixed' },
    { field: 'indirect' },
    { scene: 'base' },
    { off: 0 },
    { meshHash: 'other' },
    { path: 'lane' },
    { repeats: 24 },
    { mode: 'dense' },
  ]) {
    assert.throws(() => load(change), /lighting cache/);
  }
  assert.throws(() => transportSettings({ TRANSPORT_OFF: '4096' }), /12-bit/);
});

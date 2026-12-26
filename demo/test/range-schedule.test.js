import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gatherSchedule } from '../src/range/schedule.js';
import { refinePlanes } from '../src/range/patches.js';
import { configureTraversal } from '../src/range/gather-order.js';

test('dense and compact transport work visit the same active vertices in each phase', () => {
  const read = (name) => readFileSync(new URL('../public/range/' + name, import.meta.url));
  const data = JSON.parse(read('scene.json'));
  const raw = read('mesh.bin');
  const authored = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
  const { mesh, vertexCount } = refinePlanes({ data, mesh: authored }, new Uint32Array(data.vertices * 4));
  const copy = mesh.slice(0);
  const v = new Float32Array(mesh, 0, vertexCount * 12);
  const original = new Float32Array(copy, 0, v.length);
  const { jobs, total, bands } = gatherSchedule(mesh, vertexCount, data.groups);
  for (const mode of ['spatial', 'direction', 'spatial+first', 'direction+first', 'original', 'first']) {
    const trial = mesh.slice(0);
    const schedule = { bands };
    const early = configureTraversal(trial, vertexCount, schedule, mode);
    assert.equal(early, ['first', 'spatial+first', 'direction+first'].includes(mode));
    assert.equal(schedule.traversal, mode);
    const changed = new Float32Array(trial, 0, v.length);
    let moved = 0;
    for (const { start, period, size } of bands) {
      for (let phase = 0; phase < period; phase++) {
        const expected = [],
          actual = [];
        for (let i = phase; i < size; i += period) {
          const k = 12 * (start + i) + 7;
          expected.push(v[k]);
          actual.push(changed[k]);
          if (changed[k] !== v[k]) moved++;
          changed[k] = v[k];
        }
        assert.deepEqual(
          actual.sort((a, b) => a - b),
          expected.sort((a, b) => a - b),
        );
      }
    }
    if (mode === 'original' || mode === 'first') assert.equal(moved, 0);
    else assert(moved > total / 2);
    assert.deepEqual(new Uint8Array(trial), new Uint8Array(mesh));
  }
  const seen = new Uint8Array(vertexCount);
  const sizes = [];
  for (const { start, size, period } of bands) {
    sizes.push(size);
    for (let phase = 0; phase < period; phase++) {
      const dense = [],
        compact = [];
      for (let j = 0; j < size; j++) {
        if (j % period === phase) dense.push(v[12 * (start + j) + 7]);
      }
      for (let k = 0; k < Math.ceil(size / period); k++) {
        const j = k * period + phase;
        if (j >= size) continue;
        const index = v[12 * (start + j) + 7];
        assert.ok(index >= 0 && index < vertexCount && Number.isInteger(index));
        compact.push(index);
        seen[index]++;
      }
      assert.deepEqual(compact, dense);
    }
  }
  assert.equal(
    total,
    sizes.reduce((a, b) => a + b, 0),
  );
  assert.equal(
    jobs,
    bands.reduce((n, b) => n + Math.ceil(b.size / b.period), 0),
  );
  for (let i = 0; i < vertexCount; i++) {
    assert.equal(seen[i], Number(v[12 * i + 3] < data.groups.length));
    v[12 * i + 7] = original[12 * i + 7];
  }
  assert.deepEqual(new Uint8Array(mesh), new Uint8Array(copy));
});

test('transport work handles small interleaved meshes and unused vertices', () => {
  const ids = [1, 999, 2, 0, 1, 0, 3, 2],
    count = ids.length;
  const a = new Float32Array(count * 12);
  ids.forEach((id, i) => (a[i * 12 + 3] = id));
  const groups = [{ kind: -1 }, { kind: 0 }, { kind: 16 }, { kind: 7 }];
  const { jobs, total } = gatherSchedule(a.buffer, count, groups, [2, 1, 3]);
  assert.equal(total, 7);
  assert.equal(jobs, 4);
  assert.deepEqual(
    Array.from({ length: total }, (_, i) => a[i * 12 + 7]),
    [3, 5, 2, 7, 0, 4, 6],
  );
  for (const periods of [
    [0, 2, 3],
    [1.5, 3, 2],
    [1, 1],
    [65, 3, 1],
  ]) {
    assert.throws(() => gatherSchedule(a.buffer, count, groups, periods), /schedule/);
  }
});

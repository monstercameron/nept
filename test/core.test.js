import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as T from 'three';
import { flatten } from '../src/mesh.js';
import { emit } from '../src/network.js';

test('BVH contains every triangle once and escapes across the two trees', () => {
  const root = new T.Group();
  root.position.x = 3;
  for (const moving of [false, true]) {
    const mesh = new T.Mesh(new T.BoxGeometry(2, 2, 2), new T.MeshStandardMaterial());
    mesh.position.x = moving ? 10 : 0;
    mesh.userData.moving = moving;
    root.add(mesh);
  }
  const { vertices, nodes, tris, cut } = flatten(root);
  assert.equal(nodes[0], 2);
  assert.equal(nodes[cut * 8], 12);
  assert.equal(tris.length, 24 * 4);
  assert.equal(nodes[3], cut);
  assert.equal(nodes[cut * 8 + 3], nodes.length / 8);
  const found = new Set();
  for (let i = 0; i < nodes.length / 8; i++) {
    const row = nodes.subarray(i * 8, i * 8 + 8);
    assert.ok(row[3] > i && row[3] <= (i < cut ? cut : nodes.length / 8));
    const range = row[7],
      start = range >> 3;
    for (let j = start; j < start + (range & 7); j++) {
      assert.ok(!found.has(j));
      found.add(j);
      for (const v of tris.subarray(j * 4, j * 4 + 3)) {
        assert.equal(vertices[v * 16 + 3], Number(i >= cut));
        for (let a = 0; a < 3; a++)
          assert.ok(vertices[v * 16 + a] >= row[a] && vertices[v * 16 + a] <= row[a + 4]);
      }
    }
  }
  assert.equal(found.size, 24);
});

test('checkpoint layout, activations and PyTorch fixtures', () => {
  const models = JSON.parse(readFileSync(new URL('../public/models/networks.json', import.meta.url)));
  models.shadow = JSON.parse(readFileSync(new URL('../src/range/shadow.json', import.meta.url)));
  models.fast = JSON.parse(readFileSync(new URL('../src/range/shadow-fast.json', import.meta.url)));
  models.reflection = JSON.parse(readFileSync(new URL('../src/range/reflection.json', import.meta.url)));
  models.resolve = JSON.parse(readFileSync(new URL('../src/range/resolve.json', import.meta.url)));
  for (const key of ['room', 'bay', 'light', 'shadow', 'fast', 'reflection', 'resolve']) {
    const m = models[key];
    assert.equal(
      m.weights.length,
      { light: 314, room: 380, bay: 380, shadow: 170, fast: 95, reflection: 380, resolve: 362 }[key],
    );
    assert.throws(() => emit('testNet', { ...m, hidden: [12, 0] }), /shape/);
    assert.equal(m.inputs.length, ['reflection', 'resolve'].includes(key) ? 16 : 12);
    assert.match(emit('testNet', m), /fn testNet/);
    assert.throws(() => emit('testNet', { ...m, weights: m.weights.concat(0) }), /shape/);
    m.inputs.forEach((input, i) => {
      let a = input,
        offset = 0;
      for (const [layer, width] of [...(m.hidden ?? [16, 8]), m.outputs[i].length].entries()) {
        const n = a.length;
        const y = Array.from({ length: width }, (_, j) =>
          a.reduce((s, x, k) => s + x * m.weights[offset + j * n + k], m.weights[offset + n * width + j]),
        );
        offset += width * (n + 1);
        a = layer < 2 ? y.map((x) => Math.max(0, x)) : y;
      }
      const total = a.reduce((s, x) => s + Math.exp(x), 0);
      a.forEach((x, j) => {
        const pred = a.length === 2 || m.gates ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / total;
        assert.ok(Math.abs(pred - m.outputs[i][j]) < 1e-5);
      });
    });
  }
});

test('Sponza material layers fit the local texture array', () => {
  const load = (file) => readFileSync(new URL('../public/models/' + file, import.meta.url));
  const gltf = JSON.parse(load('Sponza.gltf'));
  assert.equal(load('sponza.rgb').length, gltf.materials.length * 256 * 256 * 3);
  assert.equal(load('Sponza.bin').length, gltf.buffers[0].byteLength);
});

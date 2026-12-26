import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { refinePlanes } from '../src/range/patches.js';

function panel() {
  const vertices = 4,
    mesh = new ArrayBuffer(48 * vertices + 24);
  const v = new Float32Array(mesh, 0, 48);
  const quad = [
    [0, 0],
    [0, 1],
    [2, 1],
    [2, 0],
  ];
  quad.forEach(([x, z], i) => v.set([x, 0, z, 1, 0, 1, 0, 0, x / 2, z, 0, 0], i * 12));
  new Uint32Array(mesh, 48 * vertices).set([0, 1, 2, 0, 2, 3]);
  return { mesh, data: { vertices, groups: [{}, { first: 0, count: 6 }] } };
}

test('patch samples exactly preserve the surface, winding and affine material coordinates', () => {
  const input = panel(),
    original = input.mesh.slice(0);
  const { mesh, vertexCount, adjacent } = refinePlanes(input, new Uint32Array(16), 0.25);
  assert.ok(vertexCount > 4);
  assert.deepEqual(input.mesh, original);
  const vertices = new Float32Array(mesh, 0, 12 * vertexCount);
  const indices = new Uint32Array(mesh, 48 * vertexCount);
  let area = 0;
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 12,
      b = indices[i + 1] * 12,
      c = indices[i + 2] * 12;
    const u = vertices[b] - vertices[a],
      v = vertices[b + 2] - vertices[a + 2];
    const m = vertices[c] - vertices[a],
      n = vertices[c + 2] - vertices[a + 2];
    const cross = v * m - u * n;
    assert.ok(cross > 0);
    area += cross * 0.5;
  }
  assert.ok(Math.abs(area - 2) < 1e-6);
  for (let i = 0; i < vertexCount; i++) {
    const k = i * 12;
    assert.equal(vertices[k + 8], vertices[k] / 2);
    assert.equal(vertices[k + 9], vertices[k + 2]);
    assert.equal(vertices[k + 1], 0);
    for (const j of adjacent.subarray(4 * i, 4 * i + 4)) {
      assert.ok(j < vertexCount);
      assert.ok(adjacent.subarray(4 * j, 4 * j + 4).includes(i));
    }
  }
});

test('a crease or a non-affine UV chart retains the authored triangles', () => {
  for (const lane of [1, 4, 8]) {
    const input = panel();
    new Float32Array(input.mesh)[lane] += 0.1;
    const { mesh, vertexCount } = refinePlanes(input, new Uint32Array(16));
    assert.equal(vertexCount, 4);
    assert.deepEqual(mesh, input.mesh);
  }
  assert.throws(() => refinePlanes(panel(), new Uint32Array(16), 0), /spacing/);
});

test('refinement leaves every animated vertex and prop triangle unchanged', () => {
  const read = (name) => readFileSync(new URL('../public/range/' + name, import.meta.url));
  const data = JSON.parse(read('scene.json'));
  const raw = read('mesh.bin');
  const mesh = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
  const original = new Uint32Array(mesh, 48 * data.vertices);
  const shell = data.groups[1],
    after = shell.first + shell.count;
  const output = refinePlanes({ mesh, data }, new Uint32Array(data.vertices * 4));
  assert.ok(output.vertexCount > data.vertices);
  assert.deepEqual(
    new Uint8Array(output.mesh, 0, 48 * data.vertices),
    new Uint8Array(mesh, 0, 48 * data.vertices),
  );
  const faces = new Uint32Array(output.mesh, 48 * output.vertexCount);
  assert.deepEqual(faces.subarray(0, shell.first), original.subarray(0, shell.first));
  assert.deepEqual(faces.subarray(faces.length - (original.length - after)), original.subarray(after));
  assert.equal(output.adjacent.length, output.vertexCount * 4);
  assert.ok(faces.every((i) => i < output.vertexCount));
  assert.ok(output.adjacent.every((i) => i < output.vertexCount));
  const v = new Float32Array(output.mesh, 0, output.vertexCount * 12);
  for (let i = data.vertices; i < output.vertexCount; i++) {
    assert.equal(v[12 * i + 3], 1);
    for (const j of output.adjacent.subarray(i * 4, i * 4 + 4)) assert.equal(v[j * 12 + 3], 1);
  }
});

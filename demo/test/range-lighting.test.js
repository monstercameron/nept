import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { rangeMesh } from '../src/range/panels.js';
import { transportGeometry } from '../src/range/transport.js';
import { first, count } from '../src/range/banner-mesh.js';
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

test('surface sampling is independent of location and material chart', () => {
  function grid(offset, uv) {
    const input = panel();
    const v = new Float32Array(input.mesh, 0, 48);
    for (let i = 0; i < 4; i++) {
      v[i * 12] += offset[0];
      v[i * 12 + 1] += offset[1];
      v[i * 12 + 2] += offset[2];
      v[i * 12 + 8] += uv;
    }
    const res = refinePlanes(input, new Uint32Array(16));
    return new Uint32Array(res.mesh, 48 * res.vertexCount);
  }
  const expected = grid([0, 0, 0], 0);
  for (const [offset, uv] of [
    [[0, -1.25, -2.8], -4],
    [[1, 0, 4.75], 0],
    [[0, 2, 5.65], -2.5],
    [[0, 0, 21], 0],
  ]) {
    assert.deepEqual(grid(offset, uv), expected);
  }
});
test('the ray hierarchy uses the same refined shell as visible surfaces and preserves the cloth range', () => {
  const read = (name) => readFileSync(new URL('../public/range/' + name, import.meta.url));
  const raw = read('mesh.bin');
  const input = rangeMesh({
    mesh: raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength),
    data: JSON.parse(read('scene.json')),
  });
  const res = refinePlanes(input, null);
  const { data, mesh } = res,
    indices = new Uint32Array(mesh, 48 * data.vertices);
  const v = new Float32Array(mesh, 0, data.vertices * 12);
  const tree = transportGeometry({ data, mesh, nedo: true });
  const used = new Set(indices.subarray(data.groups[1].first, data.groups[1].first + data.groups[1].count));
  const atlas = new Set();
  let surface = 0;
  for (let j = 0; j < tree.tris.length; j += 4) {
    if (tree.tris[j + 3] !== 1) continue;
    for (let k = j; k < j + 3; k++) {
      const id = tree.tris[k];
      used.delete(id);
      if (id < input.data.vertices) continue;
      if (v[12 * id + 8] < -1.5) atlas.add(id);
      else surface++;
    }
  }
  assert.equal(used.size, 0);
  assert.ok(atlas.size > 100 && surface > 1000);
  assert.equal(tree.triangles.length / 12, (indices.length - data.groups[0].count) / 3);
  assert.equal(tree.clothJobs.length, 7 * 15 * 23 * 2);
  for (const j of tree.clothJobs) {
    for (const id of tree.tris.subarray(j * 4, j * 4 + 3)) assert.ok(id >= first && id < first + count);
  }
});

test('strip histories round-trip in a half without aliasing screen keys, blackouts or invalid samples', () => {
  const shader = readFileSync(new URL('../src/range/transport.wgsl', import.meta.url), 'utf8');
  const [, shift, scale] = shader.match(/let history=f32\(\(fixture<<(\d+)u\)\|samples\)\/(\d+)\.;/);
  const bits = Number(shift),
    divisor = Number(scale);
  assert.ok(shader.includes(`(packed>>${bits}u)!=fixture`));
  assert.ok(shader.includes(`packed&${(1 << bits) - 1}u`));
  assert.ok(shader.includes(`unpack2x16float(old.powers).x*${divisor}.`));
  assert.ok(shader.includes('select(history,1.+light.a,screenShadow)'));
  for (let light = 0; light <= 12; light++) {
    for (let count = 1; count <= 126; count++) {
      const key = Math.f16round(((light << bits) | count) / divisor);
      assert.ok(key > 0 && key < 1);
      const packed = key * divisor;
      assert.equal(packed >> bits, light);
      assert.equal(packed & ((1 << bits) - 1), count);
    }
  }
});

test('first and subsequent strip visits sample the same luminous segment', () => {
  const shader = readFileSync(new URL('../src/range/transport.wgsl', import.meta.url), 'utf8');
  assert.ok(shader.includes('select(1.18,.59,fresh)*xi-.59'));
  for (const fresh of [false, true]) {
    const points = [];
    for (let i = 0; i < 32; i++) {
      const offset = (fresh ? 0.59 : 1.18) * ((i + 0.5) / 32) - 0.59;
      points.push(offset - 0.59, offset + 0.59);
      if (fresh) points.push(offset, offset + 1.18);
    }
    points.sort((a, b) => a - b);
    points.forEach((p, i) => assert.ok(Math.abs(p - 2.36 * ((i + 0.5) / points.length - 0.5)) < 1e-6));
  }
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Shoothouse } from '../src/range/simulation.js';
import { FrameHistory } from '../src/range/performance.js';
import { transportGeometry } from '../src/range/transport.js';

const load = (name) => readFileSync(new URL('../public/range/' + name, import.meta.url));
const assets = { data: JSON.parse(load('scene.json')), mesh: load('mesh.bin').buffer };
const game = new Shoothouse(assets);
const dt = 1 / 60;
function aimAt(id) {
  const d = game.groups[id].center.clone().sub(game.eye).normalize();
  game.pitch = -Math.asin(d.y);
  game.yaw = Math.atan2(d.x, d.z);
  game.update(0, 16 / 9);
}
test('hits follow moving targets and round state resets', () => {
  for (const id of [51, 55, 47, 85]) {
    game.reset();
    game.update(0.48, 16 / 9);
    aimAt(id);
    const hit = game.shoot();
    assert.equal(hit.group.id, id);
    assert.equal(game.score, 100);
    assert.equal(game.ammo, 14);
    assert.equal(game.hits, 1);
    game.shoot();
    assert.equal(game.ammo, 14);
    game.reload();
    game.update(2.6, 16 / 9);
    assert.equal(game.ammo, 15);
    assert.equal(game.reserve, 59);
    game.update(60, 16 / 9);
    assert.ok(game.ended);
  }
  game.reset();
  assert.equal(game.shots, 0);
  assert.equal(game.ended, false);
});
test('destructible props, lamps and moving collision bounds', () => {
  game.reset();
  aimAt(28);
  game.shoot();
  game.update(dt, 16 / 9);
  assert.equal(game.frame[82], 0);
  assert.equal(game.transforms[28 * 20 + 19], 0);
  game.update(5.6, 16 / 9);
  assert.equal(game.frame[82], 1);
  game.reset();
  aimAt(16);
  game.shoot();
  assert.ok(game.blast);
  assert.ok(game.groups[15].broken);
  game.reset();
  game.eye.x = -2;
  for (let i = 0; i < 200; i++) game.move(dt, new Set(['KeyW']));
  assert.ok(game.eye.z > 3.9 && game.eye.z < 4.5);
});
test('two-level ray hierarchy encloses each transformed vertex and excludes the viewmodel', () => {
  const accel = transportGeometry(assets);
  const verts = new Float32Array(assets.mesh, 0, assets.data.vertices * 12);
  const indices = new Uint32Array(assets.mesh, assets.data.vertices * 48);
  assert.equal(accel.first, 31373);
  assert.equal(accel.tris.length / 4, (indices.length - game.groups[0].count) / 3);
  const { nodes, triangles, tris } = accel;
  const visited = new Uint8Array(tris.length / 4);
  for (let n = 0; n < nodes.length; n += 8) {
    const leaf = nodes[n + 7],
      start = leaf >> 3;
    assert.ok(nodes[n + 3] > n / 8 && nodes[n + 3] <= nodes.length / 8);
    for (let t = start; t < start + (leaf & 7); t++) {
      visited[t]++;
      for (let corner = 0; corner < 3; corner++) {
        const id = tris[4 * t + corner],
          base = 12 * t + 4 * corner;
        assert.equal(triangles[base + 3], id);
        for (let k = 0; k < 3; k++) {
          const x = verts[12 * id + k];
          assert.equal(triangles[base + k], corner ? Math.fround(x - triangles[12 * t + k]) : x);
          assert.ok(nodes[n + k] <= x && x <= nodes[n + 4 + k]);
        }
      }
    }
  }
  assert.ok(visited.every((count) => count === 1));
  game.reset();
  for (const time of [0, 0.42, 1.85]) {
    game.update(time, 16 / 9);
    const nodes = accel.refit(game.transforms);
    const seen = new Set();
    for (let i = 0; i < nodes.length; i += 8) {
      const tag = nodes[i + 7];
      assert.ok(nodes[i + 3] > i / 8 && nodes[i + 3] <= nodes.length / 8);
      if (!tag) continue;
      const id = tag & 127,
        group = game.groups[id],
        m = group.node.matrixWorld.elements;
      seen.add(id);
      for (let j = group.first; j < group.first + group.count; j++) {
        const v = 12 * indices[j];
        for (let axis = 0; axis < 3; axis++) {
          const p =
            m[axis] * verts[v] + m[4 + axis] * verts[v + 1] + m[8 + axis] * verts[v + 2] + m[12 + axis];
          assert.ok(p >= nodes[i + axis] && p <= nodes[i + axis + 4]);
        }
      }
    }
    assert.equal(seen.size, game.groups.length - 1);
  }
});
test('disappearing and respawning props invalidate their old and new shadow bounds once', () => {
  game.reset();
  const tree = transportGeometry(assets);
  tree.refit(game.transforms);
  assert.equal(tree.changed[3], 0);
  const b = 11 * 20;
  game.transforms[b + 19] = 0;
  tree.refit(game.transforms);
  assert.equal(tree.changed[3], 1);
  const x = game.groups[11].center.x;
  assert.ok(tree.changed[0] < x && x < tree.changed[4]);
  tree.refit(game.transforms);
  assert.equal(tree.changed[3], 0);
  game.transforms[b + 12] += 1;
  game.transforms[b + 19] = 1;
  tree.refit(game.transforms);
  assert.equal(tree.changed[3], 1);
  assert.ok(tree.changed[0] < x + 1 && x + 1 < tree.changed[4]);
  assert.ok(tree.changed[0] > x);
  game.reset();
});
test('frame history includes missed callbacks and resets after a pause', () => {
  const graph = new FrameHistory();
  graph.sample(100);
  graph.sample(110);
  graph.sample(140);
  assert.deepEqual(graph.values, [10, 30]);
  assert.deepEqual(graph.sample(580), { fps: 6.25, ms: 160 });
  graph.reset();
  graph.sample(5000);
  assert.equal(graph.values.length, 0);
});

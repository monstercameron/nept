import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { InteractiveRange } from '../src/range/gameplay.js';
import { createRangePhysics } from '../src/range/physics.js';
import { projectile, flightStep, advance, contact, launchSpeed, roundMass } from '../src/range/projectile.js';
import { Transients, maxLights } from '../src/range/transients.js';
import { blast, stepOrdnance } from '../src/range/ordnance.js';
import { maxBlasts } from '../src/range/blasts.js';
import { replayEffects } from '../tools/quality/replay-effects.mjs';
import { barrelTip } from '../src/range/flashlight.js';
import { first, count } from '../src/range/banner-mesh.js';
const file = (name) => readFileSync(new URL('../public/range/' + name, import.meta.url));
const assets = {
  data: JSON.parse(file('scene.json')),
  mesh: file('mesh.bin').buffer,
  poses: file('poses.bin').buffer,
};
const tick = (game, n) => {
  for (let i = 0; i < n; i++) game.update(1 / 120, 16 / 9, true);
};
function shoot(game, o) {
  const d = o.clone().sub(game.eye).normalize();
  game.pitch = -Math.asin(d.y);
  game.yaw = Math.atan2(d.x, d.z);
  game.update(0, 16 / 9, true);
  game.spread = 0;
  return game.shoot();
}
function close(a, b, tol = 1e-6) {
  assert.ok(Math.abs(a - b) < tol, a + ' != ' + b);
}
test('swept bullets account for drag, gravity and every contact on the path', () => {
  const g = new InteractiveRange(assets);
  tick(g, 24);
  const shot = shoot(g, g.groups[3].center);
  assert.equal(g.lastProjectile, shot);
  close(shot.energy, (roundMass * launchSpeed ** 2) / 2);
  tick(g, 6);
  assert.deepEqual(
    shot.impacts.map((h) => h.id),
    [3, 4],
  );
  const [first, second] = shot.impacts;
  assert.ok(first.distance < second.distance && first.age < second.age);
  assert.ok(first.entrySpeed < launchSpeed && second.entrySpeed < first.exitSpeed);
  assert.ok(shot.dragLoss > 0);
  close(first.impulse.length(), shot.mass * (first.entrySpeed - first.exitSpeed));
  close(
    shot.energy + first.absorbed + second.absorbed + shot.dragLoss - shot.gravityWork,
    (roundMass * launchSpeed ** 2) / 2,
  );
  assert.equal(shot.energy, 0);
  assert.ok(shot.stopped && !g.bullets.includes(shot));
  g.reset();
  assert.equal(g.lastProjectile, null);
});
test('energy loss is larger at a glancing incidence and lower gravity reduces drop', () => {
  const run = (gravity, x) => {
    const s = projectile(new Vector3(), new Vector3(0, 0, 1), 0);
    for (let i = 0; i < 10; i++) advance(s, 0.005, flightStep(s, gravity, 0.005), 1, gravity);
    const hit = contact(s, 1, new Vector3(x, 0, -1).normalize(), 0.25);
    assert.ok(hit.entrySpeed > hit.exitSpeed && hit.energyIn > hit.energyOut);
    return s;
  };
  const normal = run(9.81, 0);
  assert.ok(normal.p.y < run(1.62, 0).p.y);
  assert.ok(normal.energy > run(9.81, 1.5).energy);
});
test('a broken support releases its load and clears the Jolt fragments on reset', async (t) => {
  let seed = 123;
  t.mock.method(Math, 'random', () => (seed = (1664525 * seed + 1013904223) >>> 0) / 4294967296);
  const g = new InteractiveRange(assets);
  g.physics = await createRangePhysics(g);
  t.after(() => g.physics.dispose());
  g.eye.set(5.05, 0.4, 9.4);
  tick(g, 24);
  const box = g.groups[26],
    load = g.groups[27];
  for (let i = 0; i < 2; i++) {
    shoot(g, box.center);
    tick(g, 16);
  }
  assert.ok(box.broken && !load.broken);
  assert.ok(g.fx.some((bit) => bit.shard && bit.axis));
  assert.ok(g.physics.extraCount >= 24);
  tick(g, 105);
  assert.ok(load.home.y - load.center.y > 0.51);
  g.reset();
  assert.equal(g.physics.extraCount, 0);
  assert.ok(load.home.distanceTo(load.center) < 0.001);
});
test('shooting each hanging target bends the links while keeping the rail and clasp attached', async () => {
  const g = new InteractiveRange(assets);
  g.physics = await createRangePhysics(g);
  try {
    for (const id of [55, 57, 59, 61]) {
      g.reset();
      const disc = g.groups[id];
      const { parts, nodes } = disc.hanger;
      g.eye.x = disc.home.x;
      g.eye.z = disc.home.z - 2.5;
      tick(g, 24);
      const original = nodes.map((n) => n.world.clone());
      const hit = shoot(g, disc.center);
      let flex = 0,
        travel = 0;
      for (let i = 0; i < 120; i++) {
        tick(g, 1);
        const end = nodes.at(-1).world;
        travel = Math.max(travel, end.distanceTo(original.at(-1)));
        close(nodes[0].world.distanceTo(original[0]), 0);
        close(end.distanceTo(disc.center), disc.half[0]);
        for (const [j, part] of parts.entries()) {
          const a = nodes[j],
            b = nodes[j + 1];
          const expected = original[j].clone().applyMatrix4(part.node.matrixWorld);
          close(a.world.distanceTo(expected), 0);
          close(a.world.distanceTo(b.world), a.y - b.y);
          const straight = disc.pivot.clone().lerp(end, (nodes[0].y - a.y) / (nodes[0].y - nodes.at(-1).y));
          flex = Math.max(flex, a.world.distanceTo(straight));
          assert.deepEqual(
            Array.from(g.transforms.subarray(20 * part.id, 20 * part.id + 16)),
            part.node.matrixWorld.elements.map(Math.fround),
          );
        }
      }
      assert.equal(hit.impacts[0].id, id);
      assert.ok(flex > 0.008, 'flex ' + id + ' ' + flex);
      assert.ok(travel > 0.04, 'travel ' + id + ' ' + travel);
    }
  } finally {
    g.physics.dispose();
  }
});
test('direct chain contact throws moving lights that cool to zero', () => {
  const g = new InteractiveRange(assets);
  tick(g, 24);
  const shot = shoot(g, g.groups[54].center);
  g.update(0, 16 / 9, true);
  const pass = new Transients();
  const tip = barrelTip(g.frame, g.poses);
  pass.pack(g.frame, g.poses, g);
  assert.equal(pass.lights, 1);
  assert.ok(pass.tip.distanceTo(tip) < 1e-6);
  tick(g, 3);
  const data = pass.pack(g.frame, g.poses, g);
  assert.equal(shot.impacts[0].id, 54);
  assert.equal(shot.impacts[0].graze, false);
  assert.equal(pass.lights, 1 + 4);
  assert.ok(pass.lights <= maxLights);
  assert.ok(data.every(Number.isFinite));
  const center = data.slice(16, 19),
    heat = data[24];
  tick(g, 4);
  const later = pass.pack(g.frame, g.poses, g);
  assert.notDeepEqual(later.slice(16, 19), center);
  assert.ok(later[24] < heat);
  tick(g, 52);
  pass.pack(g.frame, g.poses, g);
  assert.equal(pass.lights, 0);
});
test('a burning vent follows its puncture and its light ends at detonation', () => {
  const g = new InteractiveRange(assets);
  const tank = g.groups[16];
  const shot = shoot(g, tank.center.clone().add(new Vector3(0, 0.055, 0)));
  tick(g, 6);
  assert.equal(shot.group.id, tank.id);
  assert.ok(tank.jet);
  close(tank.jet.local.clone().applyMatrix4(tank.node.matrixWorld).distanceTo(shot.point), 0);
  const first = g.fx.find((bit) => bit.kind === 8);
  assert.ok(first);
  close(first.time, tank.jet.start + 1 / 60);
  assert.ok(first.v.dot(tank.jet.direction) > 0 && first.gravity < 0);
  assert.ok(g.fx.some((bit) => bit.kind === 11 && bit.time === tank.jet.start));
  const original = first.origin.clone();
  tank.node.matrixWorld.makeRotationY(0.7).setPosition(tank.center).multiply(tank.unpivot);
  const hole = tank.jet.local.clone().applyMatrix4(tank.node.matrixWorld);
  const normal = tank.jet.normal.clone().transformDirection(tank.node.matrixWorld);
  g.clock += 1 / 30;
  stepOrdnance(g, 1 / 30);
  g.frame[67] = g.clock;
  g.frame[70] = 0; // Isolate the jet from the earlier muzzle impulse.
  const last = g.fx.filter((bit) => bit.kind === 8).at(-1);
  close(first.origin.distanceTo(original), 0);
  close(last.origin.distanceTo(hole.addScaledVector(normal, 0.008)), 0);
  assert.ok(last.origin.distanceTo(original) > 0.02);
  const pass = new Transients();
  const data = pass.pack(g.frame, g.poses, { groups: g.groups });
  assert.equal(pass.lights, 1);
  assert.equal(pass.waves, 0);
  const emitter = last.origin.clone().addScaledVector(normal, 0.095);
  emitter.y += 0.023;
  close(emitter.distanceTo(new Vector3().fromArray(data)), 0);
  assert.ok(data[8] > data[9] && data[9] > data[10] && data[10] > 0);
  tick(g, 72);
  assert.ok(tank.broken && g.blasts.length);
  assert.equal(tank.jet, null);
  g.reset();
  pass.pack(g.frame, g.poses, g);
  assert.equal(pass.lights, 0);
});

test('delayed A/B replay preserves every light and particle after a cylinder detonates', () => {
  const g = new InteractiveRange(assets);
  const tank = g.groups[16];
  shoot(g, tank.center);
  tick(g, 12);
  const frame = g.frame.slice();
  const frozen = replayEffects(g);
  const pass = new Transients();
  const original = pass.pack(frame, g.poses, g).slice();
  assert.equal(frozen.groups.length, 1);
  assert.equal(frozen.groups[0].id, tank.id);
  tank.jet.origin.x += 1;
  tank.jet.direction.negate();
  tick(g, 72);
  assert.ok(tank.broken);
  assert.deepEqual(pass.pack(frame, g.poses, frozen), original);
});

test('fuel jet density and plume velocities are independent of simulation frequency', () => {
  let reference;
  for (const hz of [30, 60, 120, 240]) {
    const g = new InteractiveRange(assets);
    shoot(g, g.groups[16].center);
    tick(g, 3);
    const start = g.groups[16].jet.start;
    g.fx = g.fx.filter((bit) => bit.kind !== 8);
    const next = g.groups[16].jet.next;
    for (let i = 0; i < hz / 5; i++) g.update(1 / hz, 16 / 9);
    const flames = g.fx.filter((bit) => bit.kind === 8);
    assert.equal(flames.length, 24);
    assert.ok(next > start);
    for (const [i, bit] of flames.entries()) close(bit.time, next + Math.floor(i / 2) / 60);
    const plume = flames.map((bit) => [...bit.v.toArray(), bit.size]);
    reference ??= plume;
    assert.deepEqual(plume, reference);
  }
});

test('a secondary vent emerges on the side facing away from the pressure wave', () => {
  const g = new InteractiveRange(assets);
  const tank = g.groups[16];
  const axis = new Vector3(1, 0, 0);
  blast(g, tank.center.clone().addScaledVector(axis, -0.6), 5, 170);
  tick(g, 5);
  assert.ok(tank.jet && !tank.broken);
  const vent = tank.jet.local.clone().applyMatrix4(tank.node.matrixWorld);
  const offset = vent.sub(tank.center);
  assert.ok(offset.x > 0.08 && offset.x < tank.half[0] + 0.01);
  close(offset.y, 0);
  close(offset.z, 0);
  close(tank.jet.direction.dot(axis), 1);
  g.reset();
  assert.equal(tank.jet, null);
  assert.equal(g.fx.length, 0);
});

test('overlapping jet, muzzle, blast and spark lights fit with blast fronts first', () => {
  const g = new InteractiveRange(assets);
  const pass = new Transients();
  const tanks = g.groups.filter((o) => o.kind === 8);
  for (const tank of tanks) {
    tank.igniteAt = 1;
    tank.jet = { start: 0, origin: tank.center, direction: new Vector3(0, 0, -1) };
  }
  g.frame[67] = 0.1;
  g.frame[70] = 1;
  const blasts = Array.from({ length: maxBlasts }, (_, i) => ({
    p: new Vector3(i, 0, 0),
    time: 0,
    reach: 5,
    power: 170,
    radius: 2,
  }));
  const fx = Array.from({ length: 4 }, (_, slot) => ({
    kind: 40,
    spark: 1,
    slot,
    origin: g.eye,
    v: new Vector3(),
    gravity: 9.81,
    time: 0,
    life: 1,
    size: 0.01,
  }));
  const data = pass.pack(g.frame, g.poses, { groups: tanks, blasts, fx });
  assert.equal(pass.lights, maxLights);
  assert.equal(data[15], maxLights);
  assert.equal(pass.waves, maxBlasts);
  for (let i = 0; i < maxBlasts; i++) assert.equal(data[(1 + i) * 16 + 12], 2);
  assert.ok(data.every(Number.isFinite));
});

test('banner collision follows the last displayed pose and applies the impulse in rest space', () => {
  const g = new InteractiveRange(assets);
  const points = [];
  g.cloth = { shoot: (p) => points.push(p), reset() {} };
  const pose = new Float32Array(count * 20);
  for (let i = 0; i < count; i++) {
    const j = 12 * (first + i);
    pose.set(g.vertices.subarray(j, j + 3), i * 20);
    pose[i * 20 + 2] -= 0.12;
  }
  const hitAt = () => {
    g.eye.set(-5.75, 0.4, 9);
    const s = shoot(g, new Vector3(-5.75, 1.4, 10.65));
    tick(g, 5);
    const mark = g.marks.find((m) => m.triangle);
    assert.ok(mark && s.seen.has(1));
    const hit = s.impacts.find((h) => h.id < 0);
    assert.ok(hit.absorbed > 0 && hit.exitSpeed > 0);
    return hit.point;
  };
  g.updateBannerCollision(pose);
  const moved = hitAt();
  close(points[0].z - moved.z, 0.12, 0.0001);
  g.reset();
  const rest = hitAt();
  close(points[1].z - rest.z, 0, 0.0001);
  assert.ok(rest.distanceTo(moved) > 0.05);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { InteractiveRange } from '../src/range/gameplay.js';
import { strikeMechanism, updateMechanisms } from '../src/range/mechanisms.js';

const load = (name) => readFileSync(new URL('../public/range/' + name, import.meta.url));
const assets = { data: JSON.parse(load('scene.json')), mesh: load('mesh.bin').buffer };

function step(game, seconds) {
  game.clock += seconds;
  updateMechanisms(game, seconds);
}

function near(a, b, tolerance = 1e-6) {
  assert.ok(a.distanceTo(b) < tolerance, `${a.toArray()} should be near ${b.toArray()}`);
}

// setPose multiplies the exported bind rotation after the driven rotation.
// Express a rest-world landmark in mesh space before following its node.
function posed(o, landmark) {
  return landmark
    .clone()
    .sub(o.home)
    .applyMatrix4(o.rotation.clone().invert())
    .add(o.home)
    .applyMatrix4(o.node.matrixWorld);
}

test('chains rest vertically, swing together with their discs and keep raycasts on the posed mesh', () => {
  const game = new InteractiveRange(assets);
  step(game, 12);
  for (const chain of game.groups.filter((o) => o.spans)) {
    const disc = game.groups[chain.id + 1];
    near(chain.center, chain.home);
    near(disc.center, disc.home);
    const pivot = chain.home.clone();
    pivot.y += chain.half[1];
    const joint = disc.home.clone();
    joint.y += disc.half[0];
    const impulse = new Vector3(1.1, 0, 2.6);
    strikeMechanism(game, chain, chain.center, impulse);
    step(game, 0.5);
    assert.ok(disc.center.x > disc.home.x && disc.center.z > disc.home.z);
    assert.ok(chain.center.distanceTo(chain.home) > 0.007);
    near(posed(chain, pivot), pivot);
    const { parts, nodes } = disc.hanger;
    let length = 0;
    for (const [i, part] of parts.entries()) {
      const top = disc.home.clone().setY(nodes[i].y);
      const bottom = disc.home.clone().setY(nodes[i + 1].y);
      near(posed(part, top), part.start);
      near(posed(part, bottom), part.end);
      length += part.start.distanceTo(part.end);
    }
    near(posed(parts.at(-1), joint), posed(disc, joint));
    assert.ok(Math.abs(length + disc.half[0] - disc.length) < 1e-8);
    // A mesh-space triangle centroid must still be hittable after motion.
    const geo = chain.node.geometry;
    const vertex = (i) =>
      new Vector3()
        .fromBufferAttribute(geo.attributes.position, geo.index.getX(i))
        .applyMatrix4(chain.node.matrixWorld);
    const a = vertex(0),
      b = vertex(1),
      c = vertex(2);
    const center = a
      .clone()
      .add(b)
      .add(c)
      .multiplyScalar(1 / 3);
    const normal = b.sub(a).cross(c.sub(a)).normalize();
    const hits = [];
    game.ray.set(center.clone().addScaledVector(normal, 0.1), normal.negate());
    chain.node.raycast(game.ray, hits);
    assert.ok(hits.some((hit) => hit.point.distanceTo(center) < 1e-6));
    assert.deepEqual(
      [...game.transforms.slice(chain.id * 20, chain.id * 20 + 16)],
      chain.node.matrixWorld.elements.map(Math.fround),
    );
  }
});

test('swing scales with chain leverage and impulse, while opposite rim strikes reverse torsion', () => {
  const game = new InteractiveRange(assets);
  const chain = game.groups[54],
    disc = game.groups[55];
  const j = new Vector3(0, 0, 2);
  strikeMechanism(game, chain, disc.pivot, j);
  assert.equal(disc.speed, 0);
  strikeMechanism(game, chain, chain.center, j);
  const speed = disc.speed;
  assert.ok(speed > 0);
  game.reset();
  strikeMechanism(game, chain, chain.center.clone().lerp(disc.pivot, 0.5), j);
  assert.ok(Math.abs(disc.speed - speed / 2) < 1e-8);
  game.reset();
  strikeMechanism(game, chain, chain.center, j.clone().multiplyScalar(0.5));
  assert.ok(Math.abs(disc.speed - speed / 2) < 1e-8);
  const twists = [-0.2, 0, 0.2].map((x) => {
    game.reset();
    const p = disc.center.clone().add(new Vector3(x, 0, 0));
    strikeMechanism(game, disc, p, j);
    step(game, 0.2);
    near(posed(chain, disc.pivot), disc.pivot);
    near(j, new Vector3(0, 0, 2));
    return disc.twist;
  });
  assert.equal(twists[1], 0);
  assert.ok(twists[0] > 0.3 && Math.abs(twists[0] + twists[2]) < 1e-8);
});

test('damped swing is stable across frame rates and has a slower return in moon gravity', () => {
  const game = new InteractiveRange(assets),
    disc = game.groups[59];
  const swing = (fps, moon) => {
    game.reset();
    if (moon) game.toggleGravity();
    strikeMechanism(game, disc, disc.center, new Vector3(1, 0, 2.7));
    for (let i = 0; i < fps; i++) step(game, 1 / fps);
    return disc.center.clone();
  };
  const earth = swing(30, false);
  near(swing(120, false), earth, 1e-10);
  const moon = swing(60, true);
  assert.ok(earth.z < disc.home.z && moon.z > disc.home.z + 0.25);
  step(game, 25);
  near(disc.center, disc.home, 0.001);
});

test('rail and wheel impulses move the attached parts, then mounts and slats recover on their drives', () => {
  const game = new InteractiveRange(assets),
    reference = new InteractiveRange(assets);
  const impulse = new Vector3(0, 0, 2.92);
  for (const id of [50, 62, 70]) {
    const o = game.groups[id];
    strikeMechanism(game, o, o.center.clone().add(new Vector3(0.01, 0, 0)), impulse);
  }
  step(game, 0.05);
  step(reference, 0.05);
  for (const id of [50, 51, 62, 63, 70]) {
    const o = game.groups[id],
      ref = reference.groups[id];
    assert.ok(o.center.z - ref.center.z > 0.004);
  }
  const rail = game.groups[50],
    card = game.groups[51];
  const anchor = rail.home.clone().add(new Vector3(0, -0.1, 0));
  near(posed(rail, anchor), posed(card, anchor));
  step(game, 2);
  step(reference, 2);
  for (const id of [50, 51, 62, 63, 70]) near(game.groups[id].center, reference.groups[id].center);
});

test('hinges accept repeated angular impulses about their moving pins and reset cleanly', () => {
  const game = new InteractiveRange(assets);
  const impulse = new Vector3(0, 0, 2.92);
  for (const id of [47, 51, 63, 64, 85]) {
    game.reset();
    const o = game.groups[id];
    step(game, 0.2);
    const pin = o.pivot.clone().applyMatrix4(o.node.matrixWorld.clone().invert());
    strikeMechanism(game, o, o.center, impulse);
    const initial = o.speed;
    assert.ok(initial > 0);
    strikeMechanism(game, o, o.center, impulse);
    assert.equal(o.speed, 2 * initial);
    if (o.kind === 20) assert.equal(Math.sign(game.wheel.speed - 0.7), o.drive);
    step(game, 0.05);
    assert.ok(o.angle > 0);
    near(pin.applyMatrix4(o.node.matrixWorld), o.pivot);
    game.reset();
    assert.equal(o.speed, 0);
    assert.equal(o.angle, 0);
  }
});

test('a blast rebounds at the plate stop and produces positional sounds at the rack and silhouette', () => {
  const game = new InteractiveRange(assets);
  const plate = game.groups[63],
    rack = game.groups[85],
    silhouette = game.groups[47];
  const sources = [];
  game.play = (name, volume, pitch, position) => {
    if (name === 'hit_steel') sources.push(position);
  };
  silhouette.downUntil = 3.2;
  for (const o of [plate, rack, silhouette]) strikeMechanism(game, o, o.center, new Vector3(0, 0, 9));
  step(game, 3 / 120);
  assert.equal(plate.angle, 0.5);
  assert.ok(plate.speed < 0);
  step(game, 2);
  assert.ok(Math.abs(plate.angle) < 0.001);
  assert.ok(sources.includes(rack.center) && sources.includes(silhouette.center));
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Shoothouse } from '../src/range/simulation.js';
import { InteractiveRange } from '../src/range/gameplay.js';
import { RangeTour, tourShots, tourLights, allStripsOff } from '../src/range/tour.js';
import { createRangePhysics } from '../src/range/physics.js';

const load = (name) => readFileSync(new URL('../public/range/' + name, import.meta.url));
const assets = { data: JSON.parse(load('scene.json')), mesh: load('mesh.bin').buffer };
const aspect = 16 / 9,
  dt = 1 / 60;
function advance(game, frames, aim = false) {
  for (let i = 0; i < frames; i++) game.update(dt, aspect, aim);
}
function aimAt(game, p) {
  const d = p.clone().sub(game.eye).normalize();
  game.pitch = -Math.asin(d.y);
  game.yaw = Math.atan2(d.x, d.z);
  game.update(0, aspect, true);
  game.spread = 0;
}
function shootAt(game, id) {
  aimAt(game, game.groups[id].center);
  const shot = game.shoot();
  advance(game, 5, true);
  assert.equal(shot.group?.id, id);
  return shot;
}

test('both simulations supply animated transforms before each optional physics step', () => {
  for (const Range of [Shoothouse, InteractiveRange]) {
    const g = new Range(assets),
      steps = [],
      hits = [];
    let resets = 0;
    g.physics = {
      reset(game) {
        assert.equal(game, g);
        resets++;
      },
      step(game, time) {
        const o = game.groups[51];
        assert.deepEqual(
          [...game.transforms.slice(51 * 20, 51 * 20 + 16)],
          o.node.matrixWorld.elements.map(Math.fround),
        );
        steps.push(time);
      },
      impact(game, o, point, dir, impulse) {
        assert.equal(game, g);
        assert.ok(Number.isFinite(point.z));
        assert.ok(Math.abs(dir.length() - 1) < 1e-6);
        assert.ok(impulse > 0);
        hits.push(o.id);
      },
    };
    g.reset();
    g.update(dt, aspect);
    assert.equal(resets, 1);
    assert.deepEqual(steps, [0, dt]);
    aimAt(g, g.groups[11].center);
    g.shoot();
    g.update(dt, aspect);
    assert.deepEqual(steps, [0, dt, 0, dt]);
    assert.equal(hits[0], 11);
    assert.equal(g.frame.length, 84);
    assert.equal(g.transforms.length, 20 * g.groups.length);
  }
});

test('sprint, crouch, jump, wall sliding and sensitivity match the live controller', () => {
  const g = new InteractiveRange(assets);
  const walk = (frames, ...codes) => {
    const keys = new Set(codes);
    for (let i = 0; i < frames; i++) {
      g.move(dt, keys);
      g.update(dt, aspect);
    }
  };
  walk(60, 'KeyW');
  assert.ok(g.eye.z > 3 && g.eye.z < 3.3);
  g.eye.x = -2;
  walk(55, 'KeyW');
  assert.ok(g.eye.z < 4.5 && g.stride < 0.01);
  g.reset();
  walk(30, 'ShiftLeft', 'KeyW');
  assert.ok(g.velocity.z > 5 && g.sprint > 0.9);
  g.reset();
  walk(30, 'ControlLeft');
  assert.ok(Math.abs(g.eye.y + 0.35) < 0.01);
  walk(30);
  g.jump();
  walk(27);
  assert.ok(g.eye.y > 1.25 && !g.grounded);
  walk(40);
  assert.ok(g.grounded && Math.abs(g.eye.y - 0.4) < 0.01);
  g.toggleGravity();
  g.jump();
  walk(60);
  assert.ok(!g.grounded && g.eye.y > 2);
  g.reset();
  g.look(10, 0);
  const hip = g.yaw;
  advance(g, 12, true);
  assert.equal(g.zoom, 1);
  g.look(10, 0);
  assert.ok(Math.abs(g.yaw - hip * 1.64) < 1e-6);
  advance(g, 10);
  assert.equal(g.zoom, 0);
});

test('buffered trigger, count-in reload stages, dry recovery, and unrestricted session', () => {
  const g = new InteractiveRange(assets);
  const cues = [];
  g.play = (name) => cues.push(name);
  g.shoot();
  g.shoot();
  assert.equal(g.ammo, 14);
  advance(g, 6);
  assert.equal(g.ammo, 13);
  assert.equal(g.fireClip, 3);
  g.reload();
  advance(g, 81);
  assert.equal(g.ammo, 13);
  advance(g, 2);
  assert.equal(g.ammo, 15);
  assert.ok(g.reloading);
  assert.equal(g.reserve, 58);
  advance(g, 30);
  assert.ok(!g.reloading);
  assert.deepEqual(
    cues.filter((x) => x.startsWith('reload')),
    ['reload_mag_out', 'reload_mag_in'],
  );
  g.ammo = 1;
  g.shoot();
  assert.equal(g.fireClip, 6);
  advance(g, 28);
  assert.ok(g.reloading && g.emptyReload);
  advance(g, 110);
  assert.equal(g.ammo, 15);
  assert.equal(g.reserve, 43);
  assert.ok(cues.includes('reload_rack'));
  advance(g, 21);
  assert.ok(!g.reloading);
  g.eye.z = 5;
  g.ammo = g.reserve = 0;
  g.award(50);
  g.shoot();
  assert.equal(g.reserve, 60);
  assert.ok(g.reloading);
  assert.equal(g.combo, 0);
  g.play = undefined;
  g.update(2.3, aspect);
  assert.equal(g.ammo, 15);
  g.elapsed = 60;
  g.update(dt, aspect);
  assert.ok(!g.ended && g.elapsed > 60);
});

test('live swept shots score once per projectile, with separate awards for penetrated targets', () => {
  const g = new InteractiveRange(assets);
  for (const [id, score] of [
    [54, 25],
    [55, 150],
    [51, 200],
    [47, 100],
    [85, 75],
    [57, 100],
    [11, 50],
    [28, 50],
  ]) {
    g.reset();
    advance(g, 13, true);
    shootAt(g, id);
    assert.equal(g.hits, 1);
    assert.equal(g.score, score);
    if (id === 28) assert.equal(g.frame[82], 1);
    if (id === 54) assert.ok(Math.abs(g.groups[55].speed) > 0.01);
  }
  g.reset();
  advance(g, 13, true);
  aimAt(g, g.groups[3].center);
  const shot = g.shoot();
  g.update(0.003, aspect, true);
  assert.equal(shot.group, undefined);
  advance(g, 4, true);
  assert.ok(shot.seen.has(3) && shot.seen.has(4));
  assert.equal(g.groups[3].hp, 2);
  assert.ok(g.groups[4].broken);
  assert.equal(g.frame[80], 0);
  assert.equal(g.hits, 1);
  g.update(18.1, aspect);
  assert.equal(g.frame[80], 1);
  g.reset();
  for (let i = 0; i < 10; i++) g.award(10);
  assert.equal(g.score, 520);
  g.update(3.51, aspect);
  assert.equal(g.combo, 0);
});

test('wheel direction, silhouette recovery, propane chain and two grenade fuses', () => {
  const g = new InteractiveRange(assets);
  for (const id of [63, 64]) {
    g.reset();
    advance(g, 13, true);
    shootAt(g, id);
    assert.equal(Math.sign(g.wheel.speed - 0.7), id === 63 ? 1 : -1);
  }
  g.reset();
  shootAt(g, 47);
  advance(g, 35);
  assert.ok(g.groups[47].angle > 1);
  advance(g, 230);
  assert.equal(g.groups[47].angle, 0);
  g.reset();
  shootAt(g, 16);
  assert.ok(!g.blast && !g.groups[16].broken);
  advance(g, 40);
  assert.ok(g.blast && g.groups[16].broken && g.groups[11].broken);
  advance(g, 26);
  assert.ok(g.groups[27].broken);
  g.reset();
  const a = g.throwGrenade();
  g.throwGrenade();
  assert.equal(g.throwGrenade(), undefined);
  advance(g, 89);
  assert.ok(a.p.z > 4 && !g.blast);
  advance(g, 2);
  assert.ok(g.blast);
  assert.equal(g.bodies.length, 0);
  g.reset();
  g.push();
  assert.equal(g.waves.length, 1);
  assert.equal(g.blast, null);
});

test('piercing a banner keeps the wall beyond it hittable', () => {
  const g = new InteractiveRange(assets),
    events = [];
  g.cloth = {
    shoot: () => events.push('shot'),
    push: () => events.push('push'),
    reset: () => events.push('reset'),
  };
  g.eye.set(-5.75, 0.4, 9);
  aimAt(g, g.eye.clone().set(-5.75, 1.4, 10.65));
  const shot = g.shoot();
  advance(g, 5);
  assert.ok(shot.seen.has(1));
  g.push();
  g.reset();
  assert.deepEqual(events, ['shot', 'push', 'reset']);
});

test('Jolt restores displaced objects away from the player and dislodges them in moon gravity', async (t) => {
  const g = new InteractiveRange(assets);
  g.physics = await createRangePhysics(g);
  t.after(() => g.physics.dispose());
  const o = g.groups[6];
  shootAt(g, o.id);
  advance(g, 100);
  assert.ok(o.center.distanceTo(o.home) > 0.4);
  g.eye.copy(o.home);
  o.displaced = 27;
  g.update(dt, aspect);
  assert.ok(o.center.distanceTo(o.home) > 0.4);
  g.eye.set(0, 0.4, 0);
  g.update(dt, aspect);
  assert.ok(o.center.distanceTo(o.home) < 0.02);
  g.toggleGravity();
  advance(g, 6);
  assert.ok(o.center.y > o.home.y + 0.04);
  g.reset();
  assert.equal(g.gravity, 9.81);
  assert.ok(o.center.distanceTo(o.home) < 0.02);
});

test('the tour loses one unique ceiling strip per cut until reset', () => {
  const game = new InteractiveRange(assets);
  for (let seed = 0; seed < 64; seed++) {
    const events = tourLights(game, seed);
    assert.equal(events.length, 12);
    assert.deepEqual(events, tourLights(game, seed));
    let mask = 0,
      at = 0;
    for (const event of events) {
      const bit = 1 << (event.strip - 1);
      assert.equal(mask & bit, 0);
      assert.equal(event.mask, mask | bit);
      assert.ok(event.at - at > 2 && event.at - at < 8);
      at = event.at;
      mask = event.mask;
    }
    assert.equal(mask, allStripsOff);
    assert.ok(at > 51 && at < 55);
  }
});

test('Jolt tour traverses one minute, aims, reloads and loops cleanly', async (t) => {
  let seed = 23;
  t.mock.method(Math, 'random', () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
  const game = new InteractiveRange(assets);
  game.physics = await createRangePhysics(game);
  t.after(() => game.physics.dispose());
  const tour = new RangeTour(game),
    shots = [],
    fabric = [];
  game.cloth = {
    reset() {},
    push() {},
    shoot(p) {
      fabric.push(p.clone());
    },
  };
  let aimed = false,
    reloaded = false,
    mask = 0;
  for (let i = 0; i < 3600; i++) {
    const event = tour.step(dt, aspect);
    if (!tour.laps) {
      assert.equal(game.frame[75] & mask, mask);
      mask = game.frame[75];
      assert.equal(game.frame[76], Number(tour.time >= 18.66));
    }
    if (event) shots.push(event);
    aimed ||= game.zoom > 0.98;
    reloaded ||= game.reloading;
    if (i % 60 === 0) assert.ok(game.transforms.every(Number.isFinite) && game.frame.every(Number.isFinite));
  }
  assert.ok(aimed && reloaded);
  assert.equal(shots.length, tourShots.length);
  assert.ok(shots.filter((s) => s.hit?.seen.has(s.id)).length >= tourShots.length - 1);
  assert.equal(fabric.length, 2);
  assert.ok(fabric[0].distanceTo(fabric[1]) > 0.35);
  assert.equal(mask, allStripsOff);
  assert.equal(game.frame[75], 0);
  assert.equal(game.frame[76], 0);
  assert.equal(tour.laps, 1);
  assert.equal(game.shots, 0);
  assert.equal(game.ammo, 15);
  assert.equal(game.bullets.length, 0);
  assert.equal(game.score, 0);
});

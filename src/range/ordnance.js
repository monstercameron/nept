import { Vector3 as V, MathUtils } from 'three';
import { restore } from './mechanisms.js';
import data from './physics-data.json' with { type: 'json' };

const { clamp } = MathUtils;
const breakable = (k) => (k >= 1 && k <= 6) || k === 10 || k === 12 || k === 26 || k === 28;
const sounds = [
  'hit_concrete',
  'glass_break',
  'glass_break',
  'glass_break',
  'glass_break',
  'pot_break',
  'pot_break',
  'hit_can',
  'hit_steel',
  'hit_steel',
  'hit_wood',
  'hit_steel',
  'hit_card',
  'hit_card',
  'steel_ding',
  'gong',
  'hit_wood',
  'hit_steel',
  'hit_card',
  'hit_steel',
  'steel_ding',
  'steel_ding',
  'hit_card',
  'hit_card',
  'hit_steel',
  'hit_steel',
  'glass_break',
  'hit_steel',
  'glass_break',
];
const up = new V(0, 1, 0);
const rnd = () => Math.random() * 2 - 1;

function burst(game, p, kind, normal, n, speed, size, life) {
  for (let i = 0; i < n; i++) {
    const v = new V(rnd(), rnd() + 0.35, rnd())
      .add(normal)
      .multiplyScalar(speed * (0.3 + Math.random() * 0.7));
    game.fx.push({ origin: p.clone(), v, kind, time: game.clock, size: size * (0.5 + Math.random()), life });
  }
  if (game.fx.length > 256) game.fx.splice(0, game.fx.length - 256);
}

function hide(game, o) {
  o.broken = true;
  o.restoreAt = game.clock + ([8, 26, 28].includes(o.kind) ? 18 : 14);
  o.igniteAt = Infinity;
  game.transforms[o.id * 20 + 19] = 0;
  game.marks = game.marks.filter((m) => m.g !== o);
}

export function shatter(game, o) {
  if (o.broken || !breakable(o.kind)) return;
  hide(game, o);
  game.play?.(sounds[o.kind], 0.55);
  burst(game, o.center, o.kind, up, 24, 2.6, 0.021, 1.3);
}

function strike(game, shot, o, p, normal, dir) {
  const k = o.kind,
    t = game.clock,
    c = o.center;
  const absorbed = k === 17 ? 0.3 : (o.material?.absorption ?? 1),
    j = 2.9 * shot.power * absorbed;
  let points = 0,
    bull = false;
  if (k > 0) o.hit = t;
  if (k === 7) {
    const kick = new V(dir.x * (j + 0.25) + rnd() * 0.08, 0.72, dir.z * (j + 0.25));
    const magnitude = kick.length();
    game.physics?.impact(game, o, p, kick.normalize(), magnitude);
  } else game.physics?.impact(game, o, p, dir, j);
  if (breakable(k)) {
    if (--o.hp <= 0) {
      shatter(game, o);
      points = k <= 4 ? 50 : 40;
    }
  } else if (k === 7) {
    if (o.sprayUntil < 0) o.sprayUntil = t + 1.3;
    points = 25;
  } else if (k === 8) {
    o.igniteAt = Math.min(o.igniteAt, t + (Number.isFinite(o.igniteAt) ? 0.02 : 0.62));
    o.jet = normal;
  } else if (k === 9 || k === 11 || k === 13 || k === 27) points = 10;
  else if (k === 14) {
    o.speed += (dir.z * j * 1.25 * clamp(0.4 + c.y - p.y, 0.05, 0.78)) / (9.3 * 0.193);
    points = 75;
  } else if (k === 15 || k === 16 || k === 17) {
    const disc = k === 17 ? game.groups[o.id + 1] : o;
    const leverage =
      k === 17 ? clamp((disc.home.y + disc.length - p.y) / disc.length, 0, 1) : k === 15 ? 1.25 : 1;
    const w = (j * leverage) / (disc.mass * disc.length);
    disc.speed += dir.z * w;
    disc.swing += dir.x * w + (p.x - c.x) * (k === 15 ? 2 : k === 16 ? 0.8 : 0);
    bull = k === 16 && p.distanceTo(c) < 0.1;
    points = k === 17 ? 25 : k === 15 ? 100 : bull ? 150 : 75;
  } else if (k === 18 || k === 22) {
    if (k === 18) o.speed += dir.z * 7.5;
    if (o.downUntil <= t) {
      if (k === 22) o.speed = 2.6;
      o.downUntil = t + (k === 18 ? 2.4 : 3.2);
      bull = k === 18 ? Math.hypot(p.x - c.x, p.y - c.y) < 0.08 : p.y > c.y + 0.16;
      points = bull ? 200 : 100;
    }
  } else if (k === 20) {
    game.wheel.speed = clamp(game.wheel.speed + (o.drive * j * 1.25 * 1.04) / (6 * 1.2 * 1.08 + 1.2), -6, 6);
    points = 100;
  } else if (k === 23) points = 50;

  const valid = !!points || k === 8 || k === 10 || k === 12;
  if (!shot.group) Object.assign(shot, { group: o, kind: k, point: p, valid });
  if (valid) {
    if (!shot.hit) {
      shot.hit = true;
      game.hits++;
    }
    if (points) game.award(points, bull);
    else game.hitTime = t;
  }
  if (!o.broken) {
    const inverse = o.node.matrixWorld.clone().invert();
    const local = p.clone().applyMatrix4(inverse);
    game.marks.push({ g: o, local, time: t, normal: normal.clone().transformDirection(inverse) });
    if (game.marks.length > 64) game.marks.shift();
    const ring = k === 14 || k === 20 || k === 21;
    game.play?.(sounds[k] || 'hit_concrete', k ? 0.46 : 0.22, ring ? 1 + 0.055 * Math.min(game.combo, 8) : 1);
    burst(game, p, k, normal, k ? 14 : 9, k ? 3 : 2, 0.009, 0.6);
    if (k === 0 || ring || k === 15 || k === 19 || k === 11) {
      const v = dir.clone().reflect(normal).multiplyScalar(1.7).addScaledVector(up, 0.7);
      spawnBody(game, 49, p.clone().addScaledVector(normal, 0.02), v, 0.007, 6);
    }
  }
  shot.power *= 1 - absorbed;
  shot.v.multiplyScalar(1 - absorbed);
}

function muzzle(game) {
  const hip = 1 - game.zoom;
  return new V(0.18 * hip, -0.045 - 0.09 * hip, 1).multiplyScalar(0.95).applyMatrix4(game.camera);
}

export function launch(game) {
  const a = Math.random() * Math.PI * 2,
    b = game.spread * Math.sqrt(Math.random());
  const right = new V(Math.cos(game.yaw), 0, -Math.sin(game.yaw));
  const dir = game.forward.clone().addScaledVector(right, b * Math.cos(a));
  dir.y += b * Math.sin(a);
  const shot = {
    p: game.eye.clone(),
    v: dir.normalize().multiplyScalar(365),
    power: 1,
    time: game.clock,
    seen: new Set(),
  };
  game.bullets.push(shot);
  const side = 0.155 * (1 - game.zoom);
  const port = game.eye
    .clone()
    .addScaledVector(game.forward, 0.56)
    .addScaledVector(right, side + 0.03);
  port.y += 0.02 - 0.14 * (1 - game.zoom);
  const v = right.multiplyScalar(1.7 + 0.8 * Math.random()).addScaledVector(game.forward, -0.5);
  v.x += game.velocity.x;
  v.z += game.velocity.z;
  v.y = 1.9 + 0.7 * Math.random();
  spawnBody(game, 48, port, v, 0.009, 9);
  burst(game, muzzle(game), 39, game.forward, 3, 0.55, 0.036, 0.42);
  game.heat = Math.min(6, game.heat + 1);
  game.nextWisp = game.clock + 0.16;
  return shot;
}

// Sweep each segment against the posed triangles. A perforated body consumes
// energy only once, even if its front and back are crossed in different frames.
function fly(game, shot, dt) {
  shot.v.y -= game.gravity * dt;
  const dir = shot.v.clone().normalize();
  const hits = [],
    ray = game.ray;
  ray.set(shot.p, dir);
  ray.far = dt * shot.v.length();
  for (const o of game.groups) {
    if (!o.id || o.broken || shot.seen.has(o.id)) continue;
    if (o.kind === 17) {
      // Count a near pass between links, like graze_chain in the Lua script.
      const disc = game.groups[o.id + 1];
      const pivot = disc.home.clone().addScaledVector(up, disc.length);
      const end = disc.center.clone().lerp(pivot, disc.half[0] / disc.length);
      const point = new V();
      if (ray.ray.distanceSqToSegment(pivot, end, point) < 0.0006) {
        const distance = point.distanceTo(shot.p);
        if (distance > 0 && distance <= ray.far) hits.push({ distance, point, object: o.node, chain: true });
      }
      continue;
    }
    o.node.raycast(ray, hits);
  }
  ray.far = Infinity;
  let previous = 0;
  for (const hit of hits.sort((a, b) => a.distance - b.distance)) {
    const o = game.groups[hit.object.userData.groupId];
    // Each banner shares the static mesh with the concrete beyond it.
    // A cloth hit must leave the rest of that mesh eligible for this shot.
    if (hit.face?.a >= data.firstBanner) {
      const index = Math.floor((hit.face.a - data.firstBanner) / data.banners[0].mass.length);
      const id = -1 - index;
      if (shot.seen.has(id) || hit.distance - previous > dt * shot.v.length()) continue;
      game.cloth?.shoot(hit.point, dir, shot.power);
      burst(game, hit.point, 18, dir, 8, 0.95, 0.006, 0.5);
      game.play?.('hit_card', 0.18);
      shot.seen.add(id);
      continue;
    }
    if (shot.seen.has(o.id)) continue;
    const travel = (hit.distance - previous) / shot.v.length();
    if (travel > dt) break;
    dt -= travel;
    previous = hit.distance;
    shot.p.copy(hit.point);
    shot.seen.add(o.id);
    const normal = hit.chain
      ? dir.clone().negate()
      : hit.face.normal.clone().transformDirection(o.node.matrixWorld);
    if (normal.dot(dir) > 0) normal.negate();
    strike(game, shot, o, hit.point, normal, dir);
    if (shot.power < 0.12 || shot.seen.size >= 5) return false;
  }
  shot.p.addScaledVector(shot.v, dt);
  return game.clock - shot.time < 1.5;
}

function spawnBody(game, kind, p, v, radius, life) {
  const bodies = game.bodies;
  const limit = kind === 30 ? 2 : kind === 48 ? 12 : 6;
  const same = bodies.filter((b) => b.kind === kind);
  if (same.length >= limit) {
    if (kind === 30) return;
    bodies.splice(bodies.indexOf(same[0]), 1);
  }
  const body = { kind, p, v, radius, end: game.clock + life };
  bodies.push(body);
  return body;
}

export function grenade(game) {
  const v = game.forward.clone().multiplyScalar(8.2);
  v.x += game.velocity.x;
  v.z += game.velocity.z;
  v.y += 2.4;
  const p = game.eye.clone().addScaledVector(game.forward, 0.45);
  p.y = game.eye.y - 0.08;
  return spawnBody(game, 30, p, v, 0.05, 1.5);
}

// Grenades, spent cases and flattened slugs are absent from the mesh export.
// Use short collision steps against the authored boxes and the concrete floor.
function bounce(game, b, dt) {
  const { p, v, radius: r } = b;
  if (b.asleep) return;
  const n = Math.max(1, Math.ceil(dt * Math.max(90, v.length() / 0.04)));
  let impact = 0;
  for (let i = 0; i < n; i++) {
    const h = dt / n;
    v.y -= game.gravity * h;
    p.addScaledVector(v, h);
    const reflect = (axis, depth) => {
      const speed = v[axis];
      p[axis] += depth;
      if (speed * depth >= 0) return;
      impact = Math.max(impact, Math.abs(speed));
      v[axis] *= b.kind === 30 ? -0.32 : -0.46;
      if (axis === 'y') {
        v.x *= 0.83;
        v.z *= 0.83;
      }
    };
    if (p.y < -1.25 + r) reflect('y', -1.25 + r - p.y);
    for (const [x, y, z, hx, hy, hz] of game.data.colliders) {
      const dx = hx + r - Math.abs(p.x - x);
      if (dx <= 0) continue;
      const dy = hy + r - Math.abs(p.y - y),
        dz = hz + r - Math.abs(p.z - z);
      if (dy <= 0 || dz <= 0) continue;
      if (dy < dx && dy < dz) reflect('y', p.y >= y ? dy : -dy);
      else if (dx < dz) reflect('x', p.x >= x ? dx : -dx);
      else reflect('z', p.z >= z ? dz : -dz);
    }
    if (v.lengthSq() < 0.004 && p.y <= -1.25 + r + 0.001) {
      b.asleep = true;
      break;
    }
  }
  if (impact > 0.45)
    game.play?.(b.kind === 30 ? 'hit_steel' : 'shell_ping', clamp(0.07 * impact, 0.04, 0.45));
}

export function blast(game, p, reach, power) {
  game.cloth?.push(p, reach, power);
  game.waves.push({ p: p.clone(), reach, power, radius: 0, seen: new Set() });
  if (power < 100) return;
  game.blast = { p: p.clone(), time: game.clock };
  game.play?.('explosion', 0.75);
  burst(game, p, 8, up, 58, 5, 0.048, 0.86);
}

function sweep(game, w, dt) {
  const { p, reach, power } = w;
  const end = w.radius + 48 * dt,
    rb = (2.8 * power) / 170;
  const distance = p.distanceTo(game.eye);
  if (distance >= w.radius && distance < end)
    game.shake = Math.max(game.shake, clamp(((1.5 - 0.1 * distance) * power) / 170, 0.05, 1));
  for (const o of game.groups) {
    if (!o.half || o.broken || w.seen.has(o.id)) continue;
    const d = o.center.distanceTo(p);
    if (d >= end || d >= reach) continue;
    w.seen.add(o.id);
    const k = o.kind,
      dir = o.center.clone().sub(p).normalize();
    if (k === 8 && d < 1.55 * rb && !Number.isFinite(o.igniteAt)) {
      o.igniteAt = game.clock + 0.1 + Math.random() * 0.25;
      o.jet = dir;
    } else if (breakable(k) && d < rb) {
      shatter(game, o);
      game.award(25);
    } else if (k >= 14 && k <= 16) {
      const area = 4 * o.half[0] * Math.max(o.half[1], o.half[2]);
      o.speed +=
        Math.sign(dir.z) * Math.min(6, (power * (1 - d / reach) * area) / Math.max(1, 0.8 * (o.mass || 9.3)));
    } else if (k === 22 && o.downUntil <= game.clock) {
      o.speed = 3;
      o.downUntil = game.clock + 3.5;
    } else if (k < 14 || k === 23 || k >= 26) {
      const [x, y, z] = o.half;
      const area = 4 * (Math.abs(dir.x) * y * z + Math.abs(dir.y) * x * z + Math.abs(dir.z) * x * y);
      game.physics?.impact(game, o, o.center.clone(), dir, power * (1 - d / reach) * area);
    }
  }
  w.radius = end;
  return end < 16.25;
}

export function stepOrdnance(game, dt) {
  const t = game.clock;
  if (dt <= 0) return;
  game.heat = Math.max(0, game.heat - dt * 1.3);
  if (game.heat >= 0.4 && t >= game.nextWisp) {
    game.nextWisp = t + 0.04;
    burst(game, muzzle(game), 39, up, 1, 0.15, 0.018, 0.8);
    const v = game.fx.at(-1).v;
    v.x += game.velocity.x * 0.6;
    v.z += game.velocity.z * 0.6;
  }
  for (const o of game.groups) {
    if (o.broken) continue;
    if (t >= o.igniteAt) {
      hide(game, o);
      game.award(75);
      blast(game, o.center, 5, 170);
    } else if (Number.isFinite(o.igniteAt)) {
      burst(game, o.center.clone().addScaledVector(o.jet, 0.17), 8, o.jet, 2, 2.4, 0.035, 0.24);
    } else if (t < o.sprayUntil) {
      const jet = new V(0, 0.2, -1).transformDirection(o.node.matrixWorld);
      burst(game, o.center, 7, jet, 2, 1.7, 0.004, 0.6);
      game.physics?.impact(game, o, o.center.clone(), jet.negate(), 1.32 * dt);
    }
  }
  game.bodies = game.bodies.filter((b) => {
    bounce(game, b, Math.min(dt, Math.max(0, b.end - t + dt)));
    if (t < b.end) return true;
    if (b.kind === 30) blast(game, b.p, 4.8, 140);
    return false;
  });
  game.waves = game.waves.filter((w) => sweep(game, w, dt));
  game.bullets = game.bullets.filter((s) => fly(game, s, dt));
  game.fx = game.fx.filter((p) => t - p.time < p.life);
}

export function restoreProps(game, dt) {
  for (const o of game.groups) {
    if (o.material?.motion !== 1) continue;
    const clear = Math.hypot(game.eye.x - o.home.x, game.eye.z - o.home.z) ** 2 > 0.8;
    if (o.broken) {
      if (clear && game.clock >= o.restoreAt) {
        restore(o);
        game.physics?.restore?.(o);
      }
      continue;
    }
    if (o.center.y < -3) {
      hide(game, o);
      o.restoreAt = game.clock + 2;
    } else if (o.belt ? o.center.y < -0.55 : o.center.distanceToSquared(o.home) > 0.16 || o.sprayUntil >= 0) {
      o.displaced += dt;
      if (clear && o.displaced > (o.belt ? 12 : 26)) {
        game.marks = game.marks.filter((m) => m.g !== o);
        restore(o);
        game.physics?.restore?.(o);
      }
    }
  }
}

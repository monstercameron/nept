import { Vector3 as V, MathUtils } from 'three';
import { maxBlasts, blastLifetime } from './blasts.js';
import { barrelTip } from './flashlight.js';
import { count as bannerVertices } from './banner-mesh.js';
import { projectile, flightStep, advance, contact, launchSpeed } from './projectile.js';
import { restore, strikeMechanism } from './mechanisms.js';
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

// Scatter hot metal in the plane of a hard impact. Give grazing hits a
// longer tail along the incoming direction. This separate sequence keeps
// visual detail independent of spread, fracture and recoil randomness.
function sparks(game, p, normal, dir, count, power, blast = false) {
  const origin = p.clone().addScaledVector(normal, 0.018);
  const skim = dir.clone().addScaledVector(normal, -normal.dot(dir));
  let seed = (game.shots * 127 + Math.floor(game.clock * 1000) + count) >>> 0;
  const unit = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  for (let i = 0; i < count; i++) {
    const v = new V(unit() - 0.5, unit() - 0.5, unit() - 0.5);
    v.addScaledVector(normal, -v.dot(normal))
      .normalize()
      .addScaledVector(skim, 0.8)
      .addScaledVector(normal, 0.11 + unit() * 0.46)
      .multiplyScalar(1.6 + unit() * 6.4);
    if (blast) {
      v.multiplyScalar(0.8 + unit() * 0.7);
      v.y += unit() * 4.5;
    }
    const life = blast ? 0.39 + unit() * 0.66 : 0.105 + unit() * 0.26;
    game.fx.push({
      origin,
      v,
      kind: 40,
      time: game.clock,
      size: blast ? 0.002 + unit() * 0.004 : 0.0015 + unit() * 0.0025,
      life,
      slot: i % 4,
      spark: power * (0.55 + 0.45 * unit()),
      gravity: game.gravity,
    });
  }
  if (game.fx.length > 256) game.fx.splice(0, game.fx.length - 256);
}

// UVs on the static group identify the authored wood panels/bench,
// sheet steel and concrete. Rigid props have their own material IDs.
function impactMaterial(game, o, vertex) {
  if (o.kind !== 0) return o.kind;
  const u = game.vertices[vertex * 12 + 8],
    v = game.vertices[vertex * 12 + 9];
  if (u < -1.5) return 11;
  if (v >= 0.5 && v < 0.75) {
    if (u < 0.25 || (u < 0.5 && v < 0.625)) return 10;
    if (u >= 0.75 || (u >= 0.25 && u < 0.45 && v >= 0.625)) return 11;
  }
  return 0;
}

function hide(game, o) {
  o.broken = true;
  o.restoreAt = game.clock + ([8, 26, 28].includes(o.kind) ? 18 : 14);
  o.igniteAt = Infinity;
  o.jet = null;
  game.transforms[o.id * 20 + 19] = 0;
  game.marks = game.marks.filter((m) => m.g !== o);
}

// The hole belongs to the moving cylinder. Old flame particles keep their
// launch position as the next ones follow the current rigid transform.
function startJet(o, point, normal, time) {
  const inverse = o.node.matrixWorld.clone().invert();
  // Visual variation must not consume the recoil and fracture sequence.
  let seed = (o.id * 127 + Math.round(time * 1000)) >>> 0;
  o.jet = {
    local: point.clone().applyMatrix4(inverse),
    normal: normal.clone().transformDirection(inverse),
    origin: point.clone(),
    direction: normal.clone(),
    start: time,
    next: time + 1 / 60,
    random: () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296,
  };
}

function emitJet(game, o) {
  const jet = o.jet;
  jet.direction.copy(jet.normal).transformDirection(o.node.matrixWorld);
  jet.origin.copy(jet.local).applyMatrix4(o.node.matrixWorld).addScaledVector(jet.direction, 0.008);
  // Two particles per 1/60 s at every display rate. Backdate emissions
  // between updates so the jet stays continuous on a slow frame.
  while (jet.next <= game.clock + 1e-9) {
    // Pressure sends a narrow stream outward. Buoyancy curves the cooling
    // tail upward, independently of the gravity used for metal fragments.
    const rand = jet.random;
    for (let i = 0; i < 2; i++) {
      const v = new V(rand() - 0.5, rand() - 0.5, rand() - 0.5);
      v.addScaledVector(jet.direction, -v.dot(jet.direction));
      v.addScaledVector(jet.direction, 1.15 + rand() * 1.15);
      v.y += 0.21;
      game.fx.push({
        origin: jet.origin.clone(),
        v,
        kind: 8,
        time: jet.next,
        size: 0.027 + rand() * 0.019,
        life: 0.24,
        gravity: -4,
      });
    }
    jet.next += 1 / 60;
  }
  if (game.fx.length > 256) game.fx.splice(0, game.fx.length - 256);
}

export function shatter(game, o, impact) {
  if (o.broken || !breakable(o.kind)) return;
  hide(game, o);
  game.play?.(sounds[o.kind], 0.55, 1, o.center);
  const impulse = impact?.impulse;
  const speed = impact ? Math.min(4.6, 0.9 + 0.18 * Math.sqrt(impact.absorbed)) : 2.6;
  burst(game, o.center, o.kind, up, 24, speed, 0.021, 1.3);
  if (game.physics?.simulatesExtras) {
    // Launch the larger fragments from distributed points on the shell.
    // On a hit the whole cloud inherits the parent body's impulse.
    const drift = game.physics.velocityOf(o);
    for (const bit of game.fx.slice(-24)) {
      const radial = bit.v.clone().normalize();
      bit.p = bit.origin.clone().add(new V(...o.half).multiply(radial).multiplyScalar(0.88));
      bit.shard = true;
      bit.v.add(drift);
      if (impulse) bit.v.addScaledVector(impulse, Math.max(0, radial.dot(impulse)) * 0.14);
    }
  }
}

function strike(game, shot, o, p, normal, dir, vertex, impulse, power, surface) {
  const k = o.kind,
    t = game.clock,
    c = o.center;
  let points = 0,
    bull = false;
  if (k > 0) o.hit = t;
  if (o.material?.motion === 3) strikeMechanism(game, o, p, impulse);
  else if (o.material?.motion === 1)
    game.physics?.impact(game, o, p, impulse.clone().normalize(), impulse.length());
  if (breakable(k)) {
    if (--o.hp <= 0) {
      shatter(game, o, shot.impacts.at(-1));
      points = k <= 4 ? 50 : 40;
    }
  } else if (k === 7) {
    if (o.sprayUntil < 0) o.sprayUntil = t + 1.3;
    points = 25;
  } else if (k === 8) {
    if (!Number.isFinite(o.igniteAt)) game.play?.('gas_jet', 0.25, 1, p);
    o.igniteAt = Math.min(o.igniteAt, t + (Number.isFinite(o.igniteAt) ? 0.02 : 0.62));
    startJet(o, p, normal, t);
  } else if (k === 9 || k === 11 || k === 13 || k === 27) points = 10;
  else if (k === 14) {
    points = 75;
  } else if (k === 15 || k === 16 || k === 17) {
    bull = k === 16 && p.distanceTo(c) < 0.1;
    points = k === 17 ? 25 : k === 15 ? 100 : bull ? 150 : 75;
  } else if (k === 18 || k === 22) {
    if (o.downUntil <= t) {
      o.downUntil = t + (k === 18 ? 2.4 : 3.2);
      bull = k === 18 ? Math.hypot(p.x - c.x, p.y - c.y) < 0.08 : p.y > c.y + 0.16;
      points = bull ? 200 : 100;
    }
  } else if (k === 20) {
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
    const inverse = surface.node.matrixWorld.clone().invert();
    const local = p.clone().applyMatrix4(inverse);
    const material = impactMaterial(game, o, vertex);
    game.marks.push({
      g: surface,
      local,
      material,
      time: t,
      normal: normal.clone().transformDirection(inverse),
    });
    if (game.marks.length > 64) game.marks.shift();
    if (k === 15 || k === 16) game.play?.('chain', 0.23 * power, 1.03, p);
    const ring = k === 14 || k === 20 || k === 21;
    game.play?.(
      k === 17 ? 'chain' : sounds[material] || 'hit_concrete',
      material ? 0.46 : 0.22,
      ring ? 1 + 0.055 * Math.min(game.combo, 8) : 1,
      p,
    );
    const hard = ring || k === 15 || o.material?.hardness > 0.45 || material === 11;
    const count = hard ? 22 : material === 7 ? 8 : material === 0 ? 4 : 0;
    // A cylinder sheds steel chips on impact. Only vented fuel is emissive.
    burst(
      game,
      p,
      k === 8 ? 11 : material,
      normal,
      hard ? 5 : k ? 14 : 9,
      k ? 3 : 2,
      hard ? 0.004 : 0.009,
      0.6,
    );
    if (count) sparks(game, p, normal, dir, count, power * (hard ? 1 : 0.38));
    if (k === 0 || ring || k === 15 || k === 19 || k === 11) {
      const v = dir.clone().reflect(normal).multiplyScalar(1.7).addScaledVector(up, 0.7);
      spawnBody(game, 49, p.clone().addScaledVector(normal, 0.02), v, 0.007, 6);
    }
  }
}

function muzzle(game) {
  if (game.poses) return barrelTip(game.frame, game.poses);
  const hip = 1 - game.zoom;
  return new V(0.18 * hip, -0.045 - 0.09 * hip, 1).multiplyScalar(0.95).applyMatrix4(game.camera);
}

export function launch(game) {
  const a = Math.random() * Math.PI * 2,
    b = game.spread * Math.sqrt(Math.random());
  const right = new V(Math.cos(game.yaw), 0, -Math.sin(game.yaw));
  const dir = game.forward.clone().addScaledVector(right, b * Math.cos(a));
  dir.y += b * Math.sin(a);
  const shot = projectile(game.eye, dir, game.clock);
  game.lastProjectile = shot;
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

// A link triangle takes the full hit. Only use a grazing contact in a
// gap of the chain, where a point ray can miss the individual rings.
function chainGraze(o, ray, hits) {
  const pivot = o.start,
    end = o.end;
  const point = new V();
  if (ray.ray.distanceSqToSegment(pivot, end, point) >= 0.0006) return;
  const distance = point.distanceTo(ray.ray.origin);
  if (distance > 0 && distance <= ray.far) hits.push({ distance, point, object: o.node, graze: true });
}

function fabricHit(game, shot, hit, dir, power) {
  // Carry the hit back to the rest triangle for the impulse. Barycentric
  // coordinates keep the fray attached as the surface deforms.
  const triangle = [hit.face.a, hit.face.b, hit.face.c];
  const bary = hit.barycoord.toArray();
  const rest = new V();
  for (let i = 0; i < 3; i++)
    rest.addScaledVector(new V().fromArray(game.vertices, triangle[i] * 12), bary[i]);
  game.cloth?.shoot(rest, dir, power);
  game.marks.push({ g: game.groups[1], triangle, bary, time: game.clock });
  if (game.marks.length > 64) game.marks.shift();
  burst(game, hit.point, 18, dir, 8, 0.95, 0.006, 0.5);
  game.play?.('hit_cloth', 0.31, 1, hit.point);
}

function fly(game, shot, dt) {
  let remaining = Math.min(dt, game.clock - shot.time - shot.age, 1.5 - shot.age);
  const ray = game.ray;
  while (remaining > 1e-9) {
    const h = Math.min(remaining, 1 / 120);
    const step = flightStep(shot, game.gravity, h);
    const range = step.delta.length();
    if (range < 1e-10) break;
    const dir = step.delta.clone().divideScalar(range);
    const hits = [];
    ray.set(shot.p, dir);
    ray.far = range;
    for (const o of game.groups) {
      if (!o.id || o.broken || shot.seen.has(o.chainId ?? o.id)) continue;
      const start = hits.length;
      o.node.raycast(ray, hits);
      if (o.kind === 17 && hits.length === start) chainGraze(o, ray, hits);
    }
    ray.far = Infinity;
    let hit, id;
    for (const candidate of hits) {
      // Only consider a gap if no section of this chain was actually struck.
      if (
        candidate.graze &&
        hits.some(
          (other) => !other.graze && other.object.userData.groupId === candidate.object.userData.groupId,
        )
      )
        continue;
      if (hit && hit.distance <= candidate.distance) continue;
      // The cloth panels and concrete share a draw group. Each panel
      // is a separate thin surface, with the wall still hittable beyond.
      const key =
        candidate.face?.a >= data.firstBanner && candidate.face.a < data.firstBanner + bannerVertices
          ? -1 - Math.floor((candidate.face.a - data.firstBanner) / data.banners[0].mass.length)
          : candidate.object.userData.groupId;
      if (shot.seen.has(key)) continue;
      hit = candidate;
      id = key;
    }
    const fraction = hit ? Math.min(1, hit.distance / range) : 1;
    advance(shot, h, step, fraction, game.gravity);
    remaining -= h * fraction;
    if (!hit) continue;
    const normal = hit.graze
      ? dir.clone().negate()
      : hit.face.normal.clone().transformDirection(hit.object.matrixWorld);
    if (normal.dot(dir) > 0) normal.negate();
    const o = game.groups[id];
    const resistance = id < 0 ? 0.004 : hit.graze ? 0.3 : (o.material?.absorption ?? 1);
    const event = contact(shot, id, normal, resistance, !!hit.graze);
    const power = event.entrySpeed / launchSpeed;
    if (id < 0) fabricHit(game, shot, hit, dir, power);
    else
      strike(
        game,
        shot,
        o,
        hit.point,
        normal,
        dir,
        hit.face?.a,
        event.impulse,
        power,
        game.groups[hit.object.userData.surfaceId],
      );
    if (shot.stopped) return false;
  }
  return (
    shot.age < 1.5 - 1e-9 &&
    Math.abs(shot.p.x) < 12 &&
    shot.p.z > -6 &&
    shot.p.z < 35 &&
    Math.abs(shot.p.y) < 8
  );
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
    game.play?.(b.kind === 30 ? 'hit_steel' : 'shell_ping', clamp(0.07 * impact, 0.04, 0.45), 1, p);
}

export function blast(game, p, reach, power) {
  const wave = { p: p.clone(), time: game.clock, reach, power, radius: 0, seen: new Set() };
  game.waves.push(wave);
  if (power < 100) {
    game.cloth?.push(p, reach, power);
    return;
  }
  game.blast = wave;
  game.blasts.unshift(wave);
  if (game.blasts.length > maxBlasts) game.blasts.pop();
  game.play?.('explosion', 0.75, 1, p);
  sparks(game, p, up, up, 56, 1.45, true);
}

function sweep(game, w, dt) {
  const { p, reach, power } = w;
  const end = w.radius + 48 * dt,
    rb = (2.8 * power) / 170;
  if (power >= 100 && w.radius < reach) game.cloth?.push(p, reach, power, w.radius, Math.min(end, reach));
  const distance = p.distanceTo(game.eye);
  if (distance >= w.radius && distance < end)
    game.shake = Math.max(game.shake, clamp(((1.5 - 0.1 * distance) * power) / 170, 0.05, 1));
  for (const o of game.groups) {
    if (!o.half || o.broken || o.kind === 17 || w.seen.has(o.id)) continue;
    const d = o.center.distanceTo(p);
    if (d >= end || d >= reach) continue;
    w.seen.add(o.id);
    const k = o.kind,
      dir = o.center.clone().sub(p).normalize();
    if (k === 8 && d < 1.55 * rb && !Number.isFinite(o.igniteAt)) {
      o.igniteAt = game.clock + 0.1 + Math.random() * 0.25;
      // A pressure wave has no projectile intersection. Start the secondary
      // flame on the far side of the cylinder, along the outgoing wave.
      const axis = dir.lengthSq() > 0 ? dir : up;
      const outside = o.center.clone().addScaledVector(axis, Math.hypot(...o.half));
      game.ray.set(outside, axis.clone().negate());
      const hit = game.ray.intersectObject(o.node, false)[0];
      startJet(o, hit?.point ?? outside, axis, game.clock);
    } else if (breakable(k) && d < rb) {
      shatter(game, o);
      game.award(25);
    } else if (o.material?.motion === 3) {
      if (k === 22 || k === 18) o.downUntil = game.clock + 3.5;
      const area = 4 * o.half[0] * Math.max(o.half[1], o.half[2]);
      strikeMechanism(game, o, o.center, dir.multiplyScalar(Math.min(9, power * (1 - d / reach) * area)));
    } else if (o.material?.motion === 1) {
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
    } else if (o.jet) {
      emitJet(game, o);
    } else if (t < o.sprayUntil) {
      const jet = new V(0, 0.2, -1).transformDirection(o.node.matrixWorld);
      burst(game, o.center, 7, jet, 2, 1.7, 0.004, 0.6);
      game.physics?.impact(game, o, o.center.clone(), jet.negate(), 1.32 * dt);
    }
  }
  game.bodies = game.bodies.filter((b) => {
    if (!game.physics?.simulatesExtras) bounce(game, b, Math.min(dt, Math.max(0, b.end - t + dt)));
    if (t < b.end) return true;
    if (b.kind === 30) blast(game, b.p, 4.8, 140);
    return false;
  });
  game.blasts = game.blasts.filter((b) => t - b.time < blastLifetime);
  game.waves = game.waves.filter((w) => sweep(game, w, dt));
  game.bullets = game.bullets.filter((s) => fly(game, s, dt));
  game.fx = game.fx.filter((p) => !p.expired && t - p.time < p.life);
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

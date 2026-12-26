import { Matrix4, MathUtils } from 'three';
import data from './physics-data.json' with { type: 'json' };

const { clamp, damp, euclideanModulo } = MathUtils;

export function restore(o) {
  o.broken = false;
  o.hit = -100;
  o.hp = o.kind === 10 ? 3 : o.kind === 12 ? 2 : 1;
  o.igniteAt = o.restoreAt = Infinity;
  o.displaced = 0;
  o.sprayUntil = -1;
  o.center.copy(o.home);
}

export function resetMechanisms(game) {
  game.wheel = { angle: 0, speed: 0.7, hub: game.groups.find((o) => o.kind === 21).home };
  let index = 0;
  for (const o of game.groups) {
    restore(o);
    o.material = data.bodies[o.id];
    o.downUntil = -1;
    o.angle = o.kind === 14 && o.home.x > 6.9 ? -0.55 : 0;
    o.side = o.kind === 16 ? -0.38 : 0;
    o.speed = o.swing = 0;
    o.belt = o.kind > 0 && o.kind <= 12 && o.home.x < -3.6 && o.home.z < 10.9 && o.home.y > -0.2;
    if (o.kind === 15 || o.kind === 16) {
      const chain = game.groups[o.id - 1];
      o.length = chain.home.y + chain.half[1] - o.home.y;
      o.mass = o.material.mass;
    }
    if (o.kind === 20) o.drive = index++ % 2 ? -1 : 1;
  }
}

function integrate(game, o, dt, t) {
  const k = o.kind;
  if (k === 15 || k === 16) {
    const w = game.gravity / o.length,
      d = k === 16 ? 0.16 : 0.55;
    o.speed = clamp(o.speed - (w * Math.sin(o.angle) + d * o.speed) * dt, -7, 7);
    o.swing = clamp(o.swing - (w * Math.sin(o.side) + d * o.swing) * dt, -5, 5);
    if (k === 16 && Math.abs(o.swing) < 1.5 && Math.abs(o.side) < 0.42)
      o.swing += (o.swing < 0 ? -0.9 : 0.9) * dt;
    o.angle = clamp(o.angle + o.speed * dt, -1.25, 1.25);
    o.side = clamp(o.side + o.swing * dt, -1, 1);
  } else if (k === 14) {
    o.speed -= (1.73 * game.gravity * Math.sin(o.angle) + 0.9 * o.speed) * dt;
    o.angle = Math.max(-1.9, o.angle + o.speed * dt);
    if (o.angle > 0.2) {
      if (o.speed > 0.6) game.play?.('hit_steel', 0.24, 1.5);
      o.angle = 0.2;
      o.speed *= -0.72;
    }
  } else if (k === 18) {
    const goal = t < o.downUntil ? 1.45 : 0;
    o.speed += ((goal - o.angle) * 60 - 7 * o.speed) * dt;
    o.angle = clamp(o.angle + o.speed * dt, -0.5, 1.6);
  } else if (k === 22) {
    if (t < o.downUntil) {
      o.speed += 11 * Math.sin(o.angle + 0.12) * dt;
      o.angle += o.speed * dt;
      if (o.angle > 1.48) {
        if (o.speed > 0.8) game.play?.('hit_steel', 0.33, 0.95);
        o.angle = 1.48;
        o.speed *= -0.34;
      }
    } else {
      o.speed = 0;
      o.angle = Math.max(0, o.angle - 2.6 * dt);
    }
  }
}

export function updateMechanisms(game, dt) {
  const { groups, clock: t, wheel } = game;
  wheel.speed = damp(wheel.speed, wheel.speed < 0 ? -0.7 : 0.7, 0.22, dt);
  wheel.angle = (wheel.angle + wheel.speed * dt) % (2 * Math.PI);
  const steps = Math.ceil(dt * 120);
  for (const o of groups) {
    if (o.kind >= 14 && o.kind <= 22) {
      for (let i = 1; i <= steps; i++) integrate(game, o, dt / steps, t - dt + (dt * i) / steps);
    }
  }
  const m = new Matrix4(),
    q = new Matrix4(),
    r = new Matrix4();
  for (const o of groups) {
    const k = o.kind,
      p = o.center.copy(o.home);
    q.identity();
    if (k === 15 || k === 16 || k === 17) {
      const disc = k === 17 ? groups[o.id + 1] : o;
      const top = disc.home.y + disc.length;
      q.makeRotationZ(disc.side).multiply(r.makeRotationX(-disc.angle));
      p.set(0, p.y - top, 0).applyMatrix4(q);
      p.x += o.home.x;
      p.y += top;
      p.z += o.home.z;
      if (k !== 17) q.multiply(r.makeRotationY(disc.side * 0.9));
    } else if (k === 14 || k === 22) {
      const h = k === 14 ? 0.4 : -0.48;
      q.makeRotationX(k === 14 ? -o.angle : o.angle);
      p.y += h * (1 - Math.cos(o.angle));
      p.z += Math.abs(h) * Math.sin(o.angle);
    } else if (k === 19 || k === 18) {
      const far = p.z > 8,
        rate = far ? 0.75 : 0.55;
      const offset = (far ? 1.7 : 1.75) * Math.sin(t * rate + (far ? 0 : -0.64));
      p.x = (far ? 1.8 : -0.1) + offset;
      if (k === 18) {
        const h = groups[o.id - 1].home.y - o.home.y - 0.1;
        const lean = offset * rate * rate * 0.2;
        p.x += Math.sin(lean) * h;
        p.y += h * (1 - Math.cos(o.angle));
        p.z += h * Math.sin(o.angle);
        q.makeRotationZ(lean).multiply(r.makeRotationX(-o.angle));
      }
    } else if (k === 20 || k === 21) {
      q.makeRotationZ(-wheel.angle);
      p.sub(wheel.hub).applyMatrix4(q).add(wheel.hub);
      if (k === 20) {
        const w = Math.max(0, 1 - (t - o.hit) * 1.6);
        q.premultiply(r.makeRotationX(-Math.sin(w * 34) * w * 0.35));
      }
    } else if (k === 25) {
      p.x = euclideanModulo(o.home.x + 6.78 + t * 0.42, 2.86) - 6.78;
    } else if (o.belt) {
      p.x = euclideanModulo(o.home.x + 6.68 + t * 0.42, 3.08) - 6.68;
    }
    game.setPose(o, m, q);
  }
}

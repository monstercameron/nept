import { Euler, Matrix4, MathUtils, Vector3 } from 'three';
import { resetHanger, exciteHanger, stepHanger, poseHanger } from './chains.js';
import data from './physics-data.json' with { type: 'json' };

const { clamp, damp, euclideanModulo } = MathUtils;

export function restore(o) {
  o.broken = false;
  o.hit = -100;
  o.hp = o.kind === 10 ? 3 : o.kind === 12 ? 2 : 1;
  o.igniteAt = o.restoreAt = Infinity;
  o.jet = null;
  o.displaced = 0;
  o.sprayUntil = -1;
  o.center.copy(o.home);
}

// Small elastic motion relative to a driven carriage, axle or belt.
// Mass and tilt inertia include the attached load and backing hardware.
function mount(mass, inertia, frequency) {
  return {
    mass,
    inertia,
    frequency,
    offset: new Vector3(),
    velocity: new Vector3(),
    tilt: new Vector3(),
    omega: new Vector3(),
    rotation: new Matrix4(),
  };
}

export function resetMechanisms(game) {
  const hub = game.groups.find((o) => o.kind === 21);
  game.wheel = { angle: 0, speed: 0.7, hub: hub.home, rotor: hub, inertia: 1.2 };
  let wheelMass = data.bodies[hub.id].mass;
  let index = 0;
  for (const o of game.groups) {
    restore(o);
    o.material = data.bodies[o.chainId ?? o.id];
    o.downUntil = -1;
    o.angle = o.side = o.twist = 0;
    o.speed = o.swing = o.spin = 0;
    o.belt = o.kind > 0 && o.kind <= 12 && o.home.x < -3.6 && o.home.z < 10.9 && o.home.y > -0.2;
    const k = o.kind;
    if (k === 15 || k === 16) {
      const chain = game.groups[o.id - 1];
      o.length = chain.home.y + chain.half[1] - o.home.y;
      o.pivot = o.home.clone();
      o.pivot.y += o.length;
      o.mass = o.material.mass;
      o.twistInertia = o.mass * (o.half[0] ** 2 / 4 + o.half[1] ** 2 / 3);
      o.inertia = o.mass * o.length ** 2 + o.twistInertia;
      resetHanger(game.groups, o, chain);
    }
    if (k === 14 || k === 18 || k === 20 || k === 22) {
      o.pivot = o.home.clone();
      o.axis = new Vector3(k === 22 ? 1 : -1, 0, 0);
      if (k === 20) {
        o.drive = index++ % 2 ? -1 : 1;
        o.radial = o.home.clone().sub(hub.home).setZ(0);
        wheelMass += o.material.mass;
        game.wheel.inertia += o.material.mass * (o.radial.lengthSq() + o.half[0] ** 2 / 2);
        o.radial.normalize();
        // Hinge inside the overlap between the plate and its spoke.
        o.arm = 0.7 * o.half[0];
        o.inertia = o.material.mass * (o.arm ** 2 + o.half[0] ** 2 / 4);
      } else {
        o.arm = k === 18 ? game.groups[o.id - 1].home.y - o.home.y - 0.1 : k === 14 ? 0.4 : -o.half[1];
        o.pivot.y += o.arm;
        o.inertia = o.material.mass * (o.arm ** 2 + (o.half[1] ** 2 + o.half[2] ** 2) / 3);
      }
    }
    if (k === 19) o.mount = mount(o.material.mass + data.bodies[o.id + 1].mass, 0.3, 24);
    if (k === 25) o.mount = mount(2.4, 0.065, 45);
  }
  hub.mount = mount(wheelMass, game.wheel.inertia / 2, 21);
}

function strikeMount(o, p, impulse) {
  const m = o.mount;
  const torque = p.clone().sub(o.center).cross(impulse);
  if (o.kind === 21) torque.z = 0; // Spindle torque drives the wheel directly.
  m.velocity.addScaledVector(impulse, 1 / m.mass).clampLength(0, 1.5);
  m.omega.addScaledVector(torque, 1 / m.inertia).clampLength(0, 5);
}

// Reduce world-space angular impulse (r cross J) to each permitted axis.
// Keep p and impulse intact for the projectile, decals and secondary hits.
export function strikeMechanism(game, o, p, impulse) {
  const k = o.kind;
  if (k === 15 || k === 16 || k === 17) {
    const disc = k === 17 ? game.groups[o.chainId + 1] : o;
    exciteHanger(disc, p, impulse, k === 17);
    const torque = p.clone().sub(disc.pivot).cross(impulse);
    const up = disc.pivot.clone().sub(disc.center).normalize();
    const pitch = new Vector3(-Math.cos(disc.side), -Math.sin(disc.side), 0);
    const roll = new Vector3().crossVectors(up, pitch);
    // Model a swivel constrained by its diagonally seated end link.
    // Lateral hits bias its release. Rotate the kick in the plane tangent
    // to the pendulum to preserve its magnitude, even at a steep angle.
    const twist = torque.dot(up);
    const eccentricity = twist / Math.max(0.001, impulse.length() * disc.half[0]);
    const deflection = k === 17 ? 0 : clamp(1.16 * eccentricity, -0.79, 0.79);
    const c = Math.cos(deflection),
      s = Math.sin(deflection);
    const x = torque.dot(pitch),
      y = torque.dot(roll);
    disc.speed += (c * x - s * y) / disc.inertia;
    disc.swing += (s * x + c * y) / (disc.inertia * Math.cos(disc.angle));
    disc.spin += twist / disc.twistInertia;
    return;
  }
  if (k === 14 || k === 18 || k === 20 || k === 22) {
    const torque = p.clone().sub(o.pivot).cross(impulse);
    o.speed += torque.dot(o.axis) / o.inertia;
  }
  if (k === 20 || k === 21) {
    const w = game.wheel;
    const normal = new Vector3(0, 0, 1).transformDirection(w.rotor.mount.rotation);
    const torque = p.clone().sub(w.rotor.center).cross(impulse);
    // Alternating paddles drive opposite directions. A tangential hit on
    // either the spokes or a paddle also transfers its own axial moment.
    const drive = k === 20 ? o.drive * p.distanceTo(w.rotor.center) * impulse.dot(normal) : 0;
    w.speed = clamp(w.speed + (drive - torque.dot(normal)) / w.inertia, -6, 6);
    strikeMount(w.rotor, p, impulse);
  } else if (k === 18 || k === 19 || k === 25) {
    strikeMount(k === 18 ? game.groups[o.id - 1] : o, p, impulse);
  }
}

function spring(x, v, frequency, dt) {
  v.addScaledVector(x, -frequency * frequency * dt).multiplyScalar(Math.exp(-0.7 * frequency * dt));
  x.addScaledVector(v, dt);
}

function integrate(game, o, dt, t) {
  const k = o.kind;
  if (o.mount) {
    const m = o.mount;
    spring(m.offset, m.velocity, m.frequency, dt);
    spring(m.tilt, m.omega, m.frequency, dt);
  } else if (k === 15 || k === 16) {
    stepHanger(o, game.gravity, dt);
    // Spherical pendulum, with elevation measured out of the XY plane.
    // Sideways travel per radian shrinks by cos(angle) as the disc rises.
    const g = (game.gravity * o.mass * o.length) / o.inertia;
    const c = Math.cos(o.angle),
      s = Math.sin(o.angle);
    const pitch = -s * (g * Math.cos(o.side) + c * o.swing ** 2);
    const roll = (2 * s * o.speed * o.swing - g * Math.sin(o.side)) / c;
    o.speed = clamp(o.speed + (pitch - 0.55 * o.speed) * dt, -7, 7);
    o.swing = clamp(o.swing + (roll - 0.55 * o.swing) * dt, -7, 7);
    o.spin = clamp(o.spin - (28 * o.twist + 2.8 * o.spin) * dt, -12, 12);
    o.angle = clamp(o.angle + o.speed * dt, -1.25, 1.25);
    o.side = clamp(o.side + o.swing * dt, -1.15, 1.15);
    o.twist = clamp(o.twist + o.spin * dt, -1.4, 1.4);
    if (Math.abs(o.angle) === 1.25) o.speed *= -0.25;
    if (Math.abs(o.side) === 1.15) o.swing *= -0.25;
    if (Math.abs(o.twist) === 1.4) o.spin *= -0.25;
  } else if (k === 14) {
    const g = (game.gravity * o.material.mass * o.arm) / o.inertia;
    o.speed -= (g * Math.sin(o.angle) + 0.9 * o.speed) * dt;
    o.angle += o.speed * dt;
    if (o.angle < -1.9) {
      o.angle = -1.9;
      o.speed *= -0.25;
    }
    if (o.angle > 0.2) {
      if (o.speed > 0.6) game.play?.('hit_steel', 0.24, 1.5, o.center);
      o.angle = 0.2;
      o.speed *= -0.72;
    }
  } else if (k === 18 || k === 20) {
    const plate = k === 20;
    const goal = !plate && t < o.downUntil ? 1.45 : 0;
    o.speed += ((goal - o.angle) * (plate ? 370 : 60) - (plate ? 10 : 7) * o.speed) * dt;
    const angle = o.angle + o.speed * dt;
    o.angle = clamp(angle, -0.5, plate ? 0.5 : 1.6);
    if (o.angle !== angle) o.speed *= -0.25;
  } else if (k === 22) {
    if (t < o.downUntil) {
      const g = (-game.gravity * o.material.mass * o.arm) / o.inertia;
      o.speed += g * Math.sin(o.angle + 0.12) * dt;
      o.angle = Math.max(0, o.angle + o.speed * dt);
      if (o.angle === 0) o.speed = 0;
      if (o.angle > 1.48) {
        if (o.speed > 0.8) game.play?.('hit_steel', 0.33, 0.95, o.center);
        o.angle = 1.48;
        o.speed *= -0.34;
      }
    } else {
      o.speed -= (56 * o.angle + 10 * o.speed) * dt;
      o.angle = Math.max(0, o.angle + o.speed * dt);
      if (o.angle === 0) o.speed = 0;
    }
  }
}

export function updateMechanisms(game, dt) {
  const { groups, clock: t, wheel } = game;
  const steps = Math.ceil(dt * 120);
  for (let i = 1; i <= steps; i++) {
    const h = dt / steps;
    wheel.speed = damp(wheel.speed, wheel.speed < 0 ? -0.7 : 0.7, 0.22, h);
    wheel.angle = (wheel.angle + wheel.speed * h) % (2 * Math.PI);
    for (const o of groups) {
      if ((o.kind >= 14 && o.kind <= 22) || o.kind === 25) integrate(game, o, h, t - dt + i * h);
    }
  }
  const m = new Matrix4(),
    q = new Matrix4(),
    r = new Matrix4(),
    tilt = new Euler();
  for (const o of groups) {
    if (o.kind === 17) continue;
    const k = o.kind,
      p = o.center.copy(o.home);
    q.identity();
    if (o.mount) {
      const a = o.mount.tilt;
      q.makeRotationFromEuler(tilt.set(a.x, a.y, a.z));
      o.mount.rotation.copy(q);
    }
    if (k === 15 || k === 16) {
      q.makeRotationZ(o.side).multiply(r.makeRotationX(-o.angle)).multiply(m.makeRotationY(o.twist));
      poseHanger(game, o, m, q);
    } else if (k === 14 || k === 22) {
      q.makeRotationX(k === 14 ? -o.angle : o.angle);
      p.sub(o.pivot).applyMatrix4(q).add(o.pivot);
    } else if (k === 19 || k === 18) {
      const far = p.z > 8,
        rate = far ? 0.75 : 0.55;
      const offset = (far ? 1.7 : 1.75) * Math.sin(t * rate + (far ? 0 : -0.64));
      if (k === 19) {
        p.x = (far ? 1.8 : -0.1) + offset;
        p.add(o.mount.offset);
      } else {
        const rail = groups[o.id - 1];
        q.copy(rail.mount.rotation);
        o.pivot.set(0, -0.1, 0).applyMatrix4(q).add(rail.center);
        q.multiply(r.makeRotationZ(offset * rate * rate * 0.2));
        o.axis.set(-1, 0, 0).transformDirection(q);
        q.multiply(r.makeRotationX(-o.angle));
        p.set(0, -o.arm, 0).applyMatrix4(q).add(o.pivot);
      }
    } else if (k === 20 || k === 21) {
      q.copy(wheel.rotor.mount.rotation).multiply(r.makeRotationZ(-wheel.angle));
      p.sub(wheel.hub).applyMatrix4(q).add(wheel.hub).add(wheel.rotor.mount.offset);
      if (k === 20) {
        o.pivot.copy(o.radial).multiplyScalar(-o.arm).applyMatrix4(q).add(p);
        o.axis.set(o.radial.y, -o.radial.x, 0).transformDirection(q);
        r.makeRotationAxis(o.axis, o.angle);
        p.sub(o.pivot).applyMatrix4(r).add(o.pivot);
        q.premultiply(r);
      }
    } else if (k === 25) {
      p.x = euclideanModulo(o.home.x + 6.78 + t * 0.42, 2.86) - 6.78;
      p.add(o.mount.offset);
    } else if (o.belt) {
      p.x = euclideanModulo(o.home.x + 6.68 + t * 0.42, 3.08) - 6.68;
    }
    game.setPose(o, m, q);
  }
}

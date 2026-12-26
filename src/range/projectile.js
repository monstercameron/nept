import { Vector3 } from 'three';

// Game-scale calibration. Keep the range's existing launch speed and
// approximate full-stop impulse (2.9 N s). SI units throughout.
export const launchSpeed = 365;
export const roundMass = 0.008;
const muzzleEnergy = 0.5 * roundMass * launchSpeed ** 2;
const drag = 0.00135; // quadratic drag per metre

export function projectile(origin, dir, time) {
  return {
    p: origin.clone(),
    v: dir.clone().normalize().multiplyScalar(launchSpeed),
    mass: roundMass,
    time,
    age: 0,
    distance: 0,
    energy: muzzleEnergy,
    dragLoss: 0,
    gravityWork: 0,
    seen: new Set(),
    impacts: [],
    stopped: false,
  };
}

// Integrate gravity and quadratic air resistance using midpoint acceleration
// and trapezoidal displacement. A sweep is shortened to the first contact,
// then restarted with the remaining time and the new velocity.
export function flightStep(shot, gravity, dt) {
  const mid = shot.v.clone();
  mid.y -= gravity * dt * 0.5;
  const factor = 1 / (1 + drag * mid.length() * dt);
  const velocity = mid.multiplyScalar(factor);
  velocity.y -= gravity * dt * 0.5;
  const delta = velocity
    .clone()
    .add(shot.v)
    .multiplyScalar(dt * 0.5);
  return { delta, velocity };
}

export function advance(shot, dt, step, fraction, gravity) {
  const duration = dt * fraction;
  const travel = step.delta.length() * fraction;
  shot.age += duration;
  shot.distance += travel;
  shot.p.addScaledVector(step.delta, fraction);
  // Preserve the swept hit location while integrating only to contact.
  const next = fraction === 1 ? step.velocity : flightStep(shot, gravity, duration).velocity;
  const work = -shot.mass * gravity * (next.y + shot.v.y) * duration * 0.5;
  shot.gravityWork += work;
  shot.v.copy(next);
  const energy = 0.5 * shot.mass * next.lengthSq();
  shot.dragLoss += shot.energy + work - energy;
  shot.energy = energy;
}

// Convert each authored fraction of velocity absorbed on a fresh round
// into an energy cost. Oblique strikes see a longer path through the prop.
// A spent projectile cannot keep piercing by the same percentage forever.
export function contact(shot, id, normal, absorption, graze = false) {
  const entrySpeed = shot.v.length();
  const incidence = Math.abs(shot.v.dot(normal)) / Math.max(1e-8, entrySpeed);
  const loss = (muzzleEnergy * absorption * (2 - absorption)) / Math.max(0.45, incidence);
  const before = shot.energy;
  const remaining = Math.max(0, before - loss);
  const exitSpeed = Math.sqrt((2 * remaining) / shot.mass);
  const impulse = new Vector3().copy(shot.v).multiplyScalar(shot.mass * (1 - exitSpeed / entrySpeed));
  const record = {
    id,
    point: shot.p.clone(),
    distance: shot.distance,
    age: shot.age,
    entrySpeed,
    exitSpeed,
    energyIn: before,
    energyOut: remaining,
    absorbed: before - remaining,
    impulse,
    graze,
  };
  shot.impacts.push(record);
  shot.seen.add(id);
  shot.v.multiplyScalar(exitSpeed / entrySpeed);
  shot.energy = remaining;
  shot.stopped = remaining === 0;
  return record;
}

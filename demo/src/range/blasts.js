import { Vector3 } from 'three';

export const maxBlasts = 4;
export const blastLifetime = 2.15;
export const billows = 13;

// Parametric trajectories in world space. Each rising pocket of hot gas
// becomes a smoke plume at the same position instead of popping out.
const zero = new Vector3();
const center = new Vector3();
const axis = new Vector3();
const pockets = Array.from({ length: billows }, (_, i) => {
  const a = i * 2.39996323;
  const radius = i === 0 ? 0 : 0.28 + (0.46 * ((i * 7) % 11)) / 11;
  return {
    x: Math.cos(a) * radius,
    z: Math.sin(a) * radius,
    y: i === 0 ? 0.28 : (0.14 + ((i * 5) % 13) / 13) * 0.93 - 0.25,
    hot: 0.39 + (0.27 * ((i * 3) % 7)) / 7,
    size: i === 0 ? 0.8 : 0.29 + (0.22 * ((i * 7) % 13)) / 13,
    delay: i === 0 ? 0 : 0.006 + ((i * 7) % 13) * 0.005,
  };
});

function pulse(time) {
  const flare = 48 * Math.exp(-time * 17);
  const fire = 19 * Math.exp(-time * 4.65) * (1 + 0.115 * Math.sin(54 * time) + 0.09 * Math.cos(35 * time));
  const tail = Math.max(0, Math.min(1, (0.86 - time) / 0.26));
  return (flare + fire) * tail * tail;
}

export function blastLight(fx, blast, time) {
  const age = Math.max(0, time - blast.time);
  const power = (pulse(age) * blast.power) / 170;
  if (power <= 0) return;
  center.copy(blast.p);
  center.y += 0.12 + age * 1.35;
  const hot = Math.exp(-age * 10);
  // Store the physical wave origin separately from the rising flame light.
  fx.add(
    center,
    9,
    blast.p,
    0,
    power,
    power * (0.138 + 0.222 * hot),
    power * (0.012 + 0.055 * hot),
    age,
    blast.radius,
    blast.reach,
  );
  if (blast.radius < 16.25) fx.waves++;
}

export function blastCloud(fx, blast, time) {
  const age = Math.max(0, time - blast.time);
  const turn = blast.time * 11.76;
  const c = Math.cos(turn),
    s = Math.sin(turn);
  const strength = blast.power / 170;
  for (const [i, plume] of pockets.entries()) {
    const t = age - plume.delay;
    const life = blastLifetime - plume.delay;
    if (t < 0 || t >= life) continue;
    const rise = 1 - Math.exp(-9 * t);
    const expansion = (0.13 + rise + 0.18 * t) * strength;
    center.copy(blast.p);
    axis.set(c * plume.x - s * plume.z, plume.y, s * plume.x + c * plume.z);
    center.addScaledVector(axis, expansion);
    center.x += 0.19 * t * t;
    center.y = Math.max(-1.17, center.y + 0.12 + t * (1.09 + 0.5 * plume.y));
    const size = plume.size * (0.24 + rise + 0.8 * t) * strength;
    const heat = Math.max(0, 1 - t / plume.hot);
    const energy = pulse(age) * (0.045 + 0.125 * heat) * heat;
    const density = Math.min(1, (life - t) * 1.5) * (i === 0 ? 0.95 : 0.79);
    fx.add(center, size, zero, 10, energy, heat, density, t, turn + i * 17.39, life);
  }
}

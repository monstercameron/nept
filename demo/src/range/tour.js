import { Vector3 } from 'three';
import data from './physics-data.json' with { type: 'json' };

// Attract mode uses the same camera, pose, raycast and score path as a player.
export const tourDuration = 60;
const path = [
  [0, 2.68, 1.06],
  [1.45, 0.32, 0.32],
  [2.82, -1.77, 0.52],
  [4.72, -1.06, 1.33],
  [6.54, -1.48, 2.58],
  [8.4, -0.53, 2.96],
  [10.2, 0.55, 2.04],
  [12.6, -0.17, 2.56],
  [15.4, -0.12, 5.01],
  [18.1, -0.48, 6.52],
  [21.8, -2.08, 7.93],
  [24.1, -2.31, 9.34],
  [27.1, -2.23, 11.1],
  [30.5, -2.1, 12.98],
  [33.7, -2.91, 12.61],
  [35.16, -3.22, 12.27],
  [36.7, -2.28, 11.1],
  [38.25, -0.48, 10.24],
  [39.98, 1.73, 10.59],
  [41.7, 2.95, 10.28],
  [44.3, 3.43, 8.89],
  [47.5, 2.51, 7.48],
  [50.1, 1.66, 6.17],
  [52.2, 0.09, 5.96],
  [54.6, -0.22, 3.71],
  [57.05, -0.62, 1.65],
  [58.7, 1.76, 0.46],
  [60, 2.68, 1.06],
];
// Time, scene group, use sights. Group zero is an open view down the lane.
export const tourShots = [
  [4.63, 7, true],
  [5.96, 5, false],
  [7.12, 6, false],
  [8.44, 59, true],
  [9.81, 11, true],
  [10.87, 16, false],
  [13.03, 51, true],
  [15.58, 53, true],
  [17.88, 19, false],
  [20.11, 61, true],
  [21.96, 82, true],
  [24.11, 38, true],
  [26.3, 41, false],
  [29.32, 63, true],
  [31.54, 66, true],
  [34.52, -2, true, -0.21, 0.19],
  [35.46, -2, false, 0.23, -0.24],
  [37.91, 47, true],
  [39.03, 48, true],
  [40.31, 49, false],
  [41.55, 30, false],
  [43.39, 34, true],
  [45.61, 85, true],
  [46.67, 87, false],
  [47.8, 89, false],
  [49.64, 27, false],
  [52.04, 23, false],
  [54.44, 55, true],
  [56.76, 57, true],
];
// Negative IDs address fabric panels in the same order as projectile hits.
const panels = data.banners.map(({ header: h }) => new Vector3(h[4], h[5] - 1.04, h[6]));
const beats = [[0, 0, false], ...tourShots, [59.65, 0, false]];
const smooth = (t) => {
  t = Math.min(1, Math.max(0, t));
  return t * t * (3 - 2 * t);
};
// Bit 0 is the left strip in the first row, bit 1 its right partner.
// Sample intervals and the order once per lap, independent of shot spread.
const rows = [-1.2, 5.7, 10.5, 16.35, 21.6, 26.1];
export const allStripsOff = 0xfff;
export function tourLights(game, seed) {
  let state = seed >>> 0;
  const random = () => (state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 4294967296;
  const gaps = Array.from({ length: 12 }, () => 3.15 + random() * 2.35);
  const scale = (51.3 + random() * 3.5) / gaps.reduce((a, b) => a + b, 0);
  const events = [];
  let at = 0,
    mask = 0;
  for (const gap of gaps) {
    at += gap * scale;
    const shot = tourShots.reduce((a, b) => (Math.abs(a[0] - at) < Math.abs(b[0] - at) ? a : b));
    const target = shot[1] < 0 ? panels[-shot[1] - 1] : game.groups[shot[1]].home;
    const [x, z] = tourPosition(at);
    let best = -Infinity,
      strip = 0;
    for (let i = 0; i < 12; i++) {
      if (mask & (1 << i)) continue;
      const sx = i % 2 ? 3.1 : -3.1,
        sz = rows[i >> 1];
      // Let the left banner catch a pool of light until the shots land.
      // The front pair illuminate the return to the firing line.
      const reserve = (i === 4 && at < 36.6) || (i === 6 && at < 35.6) || (i < 2 && at < 41);
      const distance = Math.hypot(sx - target.x, sz - target.z);
      const ahead = (sx - x) * (target.x - x) + (sz - z) * (target.z - z);
      const score = 5 * random() - distance * 0.32 + (ahead > 0 ? 2 : 0) - (reserve ? 20 : 0);
      if (score > best) {
        best = score;
        strip = i + 1;
      }
    }
    mask |= 1 << (strip - 1);
    events.push({ at, strip, mask });
  }
  return events;
}

function slope(i, axis) {
  if (!i || i === path.length - 1) return 0;
  const a = path[i - 1],
    b = path[i],
    c = path[i + 1];
  const x = (b[axis] - a[axis]) / (b[0] - a[0]),
    y = (c[axis] - b[axis]) / (c[0] - b[0]);
  return x * y > 0 ? (2 * x * y) / (x + y) : 0;
}
// Monotone cubic speed through the narrow passages. No sideways overshoot
// between waypoints, including the gap between the two front benches.
export function tourPosition(t) {
  let i = 0;
  while (i + 2 < path.length && t > path[i + 1][0]) i++;
  const a = path[i],
    b = path[i + 1],
    span = b[0] - a[0],
    u = (t - a[0]) / span;
  return [1, 2].map(
    (k) =>
      a[k] + smooth(u) * (b[k] - a[k]) + span * u * (1 - u) * ((1 - u) * slope(i, k) - u * slope(i + 1, k)),
  );
}
function angles(eye, point) {
  if (!point) return [0, 0.0273];
  const x = point.x - eye.x,
    y = point.y - eye.y,
    z = point.z - eye.z;
  return [Math.atan2(x, z), -Math.atan2(y, Math.hypot(x, z))];
}
function turn(a, b) {
  return Math.atan2(Math.sin(b - a), Math.cos(b - a));
}

export class RangeTour {
  constructor(game, seed) {
    this.game = game;
    this.seed = seed;
    this.lights = tourLights(game, seed ?? crypto.getRandomValues(new Uint32Array(1))[0]);
    this.time = 0;
    this.next = 1;
    this.reload = false;
    this.lastPoint = null;
    this.distance = 0;
    this.laps = 0;
  }
  restart() {
    this.flashlightOverride = undefined;
    this.game.reset();
    if (this.seed === undefined)
      this.lights = tourLights(this.game, crypto.getRandomValues(new Uint32Array(1))[0]);
    this.time = 0;
    this.next = 1;
    this.reload = false;
    this.lastPoint = null;
    this.distance = 0;
  }
  step(dt, aspect) {
    const game = this.game;
    if (this.time + dt >= tourDuration - 1e-9) {
      dt = Math.max(0, this.time + dt - tourDuration);
      this.restart();
      this.laps++;
    }
    const t = (this.time += dt);
    const [x, z] = tourPosition(t);
    const travel = t <= dt ? 0 : Math.hypot(x - game.eye.x, z - game.eye.z);
    this.distance += travel;
    const speed = dt > 0 ? Math.min(1, travel / dt) : 0;
    game.eye.set(x, 0.4 + Math.sin(9.2 * this.distance) * 0.008 * speed, z);
    game.walk = this.distance * 4.6;
    game.stride = speed * 0.49;
    game.moving = speed > 0.04;
    const [previous, oldId, wasAiming] = beats[this.next - 1];
    const [cue, id, aim, dx = 0, dy = 0] = beats[this.next] ?? beats.at(-1);
    const group = game.groups[id];
    let target = id ? group?.center : null;
    // Catch the outer rings of suspended targets so the camera sees
    // the disc twist, the links recoil and the pendulum return.
    if (group?.hanger) {
      target = target.clone();
      target.x += (id === 59 || id === 55 ? 1 : -1) * group.half[0] * 0.52;
      target.y -= 0.12 * group.half[0];
    }
    if (id < 0) {
      target = panels[-id - 1].clone();
      target.x += dx;
      target.y += dy;
    }
    // The camera samples the previous tick. Lead the conveyor through this
    // frame and the next projectile sweep without moving the prop itself.
    if (group?.belt) {
      target = target.clone();
      target.x += 0.36 * (dt + Math.max(dt, target.distanceTo(game.eye) / 365));
    }
    // Walk across the color wall twice, first in warm overhead light and
    // again at the end with only the gun light and practicals. Keep yaw
    // continuous as the sight crosses the +/- pi boundary.
    const start = previous === 0;
    const wallLook = new Vector3(
      1.04 - 3.67 * smooth(t / 3.18),
      -0.29 - 0.31 * Math.sin(Math.PI * Math.min(1, t / 3)),
      -2.8,
    );
    if (!id) wallLook.x = 1.04;
    const a = angles(game.eye, start ? wallLook : this.lastPoint),
      b = angles(game.eye, id ? target : wallLook);
    // Pause on the ripple after the second shot. Keep the cloth center
    // visible as the sights lower, then turn back toward the plate rack.
    const hanger = game.groups[oldId]?.hanger;
    const propane = game.groups[oldId]?.kind === 8;
    const hold = start ? 2.68 : oldId < 0 && id > 0 ? 1.14 : propane ? 1.04 : hanger ? 0.65 : 0.24;
    const lead = id < 0 ? 0.18 : 0.36;
    const blend = smooth((t - previous - hold) / Math.max(0.18, cue - previous - hold - lead));
    // Let the physical kick finish, then gently settle back onto the mark.
    const r = game.recoil;
    const release = 1 - smooth((t - previous - 0.06) / 0.38);
    const yaw = a[0] + (start ? b[0] - a[0] : turn(a[0], b[0])) * blend + (r.currentX - r.restX) * release;
    const pitch = a[1] + (b[1] - a[1]) * blend - (r.currentY - r.restY) * release;
    game.turnX = t <= dt ? 0 : turn(game.yaw, yaw);
    game.turnY = t <= dt ? 0 : pitch - game.pitch;
    game.yaw = yaw;
    game.pitch = pitch;
    const ads = (aim && cue - t < 0.58) || (wasAiming && t - previous < 0.17);
    if (t >= 32.04 && !this.reload) {
      game.reload();
      this.reload = true;
    }
    game.flashlight = this.flashlightOverride ?? t >= 18.66;
    game.update(dt, aspect, ads);
    let event = null;
    if (t + 1e-9 >= cue && id) {
      this.next++;
      // Hold the impact point while the prop tumbles or disappears.
      this.lastPoint = target.clone();
      const hit = game.shoot();
      game.update(0, aspect, ads);
      event = { cue, id, hit };
    }
    game.frame[75] = this.lights.findLast((l) => l.at <= t)?.mask ?? 0;
    return event;
  }
}

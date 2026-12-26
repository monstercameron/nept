import { Euler, Matrix4, Vector3, MathUtils } from 'three';

const { clamp, damp } = MathUtils;
const floor = -1.25;
const axis = (keys, right, left) => Number(keys.has(right)) - Number(keys.has(left));

export function resetPlayer(g) {
  g.eye.set(0, 0.4, 0);
  g.pitch = 0.0273;
  g.sensitivity ??= 1;
  g.velocity = new Vector3();
  g.grounded = true;
  g.crouch = false;
  g.jumpUntil = -1;
  g.height = 1.65;
  g.moon = false;
  g.gravity = 9.81;
  g.lean = g.sprint = g.aimTime = g.shake = g.bloom = g.turnX = g.turnY = 0;
  g.spread = 0.0085;
  g.recoil = { x: 0, y: 0, restX: 0, restY: 0, currentX: 0, currentY: 0 };
  g.springs = {
    back: new Spring(784, 44.8),
    pitch: new Spring(625, 31),
    roll: new Spring(400, 20),
    height: new Spring(196, 16),
    x: new Spring(225, 21),
    y: new Spring(225, 21),
  };
}

// Sweep the player separately along each axis, allowing sliding and landings on benches.
function translate(g, dt) {
  const p = g.eye,
    v = g.velocity;
  let feet = p.y - g.height;
  const height = damp(g.height, g.crouch ? 0.9 : 1.65, 14, dt);
  let top = 3;
  const test = (x, z, bodyHeight) => {
    for (const [cx, cy, cz, hx, hy, hz] of g.data.colliders) {
      if (cy + hy <= feet + 0.001 || cy - hy >= feet + bodyHeight + 0.1) continue;
      if (Math.abs(x - cx) < hx + 0.22 && Math.abs(z - cz) < hz + 0.22) return false;
    }
    for (const o of g.groups) {
      if (!o.half || o.broken || o.kind === 17) continue;
      const [hx, hy, hz] = o.half,
        c = o.center;
      if (c.y + hy <= feet + 0.001 || c.y - hy >= feet + bodyHeight + 0.1) continue;
      if (Math.abs(x - c.x) < hx + 0.21 && Math.abs(z - c.z) < hz + 0.21) return false;
    }
    return true;
  };
  if (height <= g.height || test(p.x, p.z, height)) g.height = height;
  if (test(p.x + v.x * dt, p.z, g.height)) p.x += v.x * dt;
  if (test(p.x, p.z + v.z * dt, g.height)) p.z += v.z * dt;
  let support = floor;
  const bounds = (x, y, z, hx, hy, hz) => {
    if (Math.abs(p.x - x) >= hx + 0.22 || Math.abs(p.z - z) >= hz + 0.22) return;
    if (y + hy <= feet + 0.001) support = Math.max(support, y + hy);
    if (y - hy >= feet + g.height + 0.099) top = Math.min(top, y - hy);
  };
  for (const c of g.data.colliders) bounds(...c);
  for (const o of g.groups) {
    if (o.half && !o.broken && o.kind !== 17) bounds(o.center.x, o.center.y, o.center.z, ...o.half);
  }
  v.y -= g.gravity * dt;
  feet += v.y * dt;
  if (feet + g.height + 0.1 > top) {
    feet = top - g.height - 0.1;
    v.y = Math.min(0, v.y);
  }
  if (feet <= support) {
    if (!g.grounded) {
      const strength = clamp(-v.y / 4.4, 0.15, 1.6);
      g.springs.height.v -= 0.95 * strength;
      g.springs.pitch.v -= 0.9 * strength;
      g.play?.('land_thud', 0.32 * strength, 1);
    }
    feet = support;
    v.y = 0;
    g.grounded = true;
    if (g.jumpUntil > g.clock) {
      g.jumpUntil = -1;
      v.y = g.moon ? 4.6 : 4.4;
      g.grounded = false;
      g.springs.height.v -= 0.35;
    }
  } else g.grounded = false;
  p.y = feet + g.height;
  if (Math.abs(p.x) > 7.7 || p.z < -3.3 || p.z > 30.9 || p.y > 3.2 || p.y < -1.4) {
    p.set(0, 0.4, 0);
    g.height = 1.65;
    v.set(0, 0, 0);
  }
}

export function movePlayer(g, dt, keys) {
  if (dt <= 0) return;
  const k = 1 - 0.36 * g.zoom;
  g.yaw += axis(keys, 'ArrowRight', 'ArrowLeft') * 2.1 * dt * k;
  g.pitch = clamp(g.pitch + axis(keys, 'ArrowDown', 'ArrowUp') * 1.5 * dt * k, -1.25, 1.25);
  const x = axis(keys, 'KeyD', 'KeyA'),
    f = axis(keys, 'KeyW', 'KeyS');
  const shift = keys.has('ShiftLeft') || keys.has('ShiftRight');
  g.crouch = keys.has('ControlLeft') || keys.has('ControlRight') || keys.has('KeyC');
  const sprint = shift && f > 0 && !g.crouch && g.zoom < 0.3 && !g.reloading;
  const speed =
    ((g.crouch ? 1.7 : sprint ? 5.9 : 3.3) * (1 - 0.45 * g.zoom) * (f < 0 ? 0.88 : 1)) /
    Math.max(1, Math.hypot(x, f));
  const sin = Math.sin(g.yaw),
    cos = Math.cos(g.yaw),
    v = g.velocity;
  const rate = !g.grounded ? 2.5 : x || f ? 14 : 11;
  v.x = damp(v.x, (f * sin + x * cos) * speed, rate, dt);
  v.z = damp(v.z, (f * cos - x * sin) * speed, rate, dt);
  const x0 = g.eye.x,
    z0 = g.eye.z;
  const steps = Math.ceil(dt * 90);
  for (let i = 0; i < steps; i++) translate(g, dt / steps);
  const distance = Math.hypot(g.eye.x - x0, g.eye.z - z0);
  const real = g.grounded ? distance / dt : 0;
  g.moving = real > 0.01;
  const running = sprint && real > 4 && g.shotUntil <= g.clock && g.clock - g.lastShot >= 0.09;
  g.sprint = damp(g.sprint, +running, running ? 9 : 17, dt);
  g.lean = damp(g.lean, clamp((v.x * cos - v.z * sin) / 3.3, -1, 1), 8, dt);
  const step = Math.floor(g.walk / Math.PI);
  g.walk += real * dt * (running ? 2.16 : 3.0);
  g.stride = damp(g.stride, clamp(real / 3.3, 0, 1.8), 14, dt);
  if (step !== Math.floor(g.walk / Math.PI))
    g.play?.('footstep', g.crouch ? 0.08 : running ? 0.25 : 0.17, 0.94 + Math.random() * 0.12);
}

class Spring {
  constructor(stiffness, damping) {
    this.k = stiffness;
    this.d = damping;
    this.x = this.v = 0;
  }
  advance(dt, target = 0) {
    const steps = Math.ceil(dt * 240);
    for (let i = 0; i < steps; i++) {
      this.v += (((target - this.x) * this.k - this.v * this.d) * dt) / steps;
      this.x += (this.v * dt) / steps;
    }
    return this.x;
  }
}

export function recoil(g) {
  const r = g.recoil,
    s = g.springs,
    hold = g.crouch ? 0.78 : 1;
  const up = (0.0235 - 0.0065 * g.zoom) * hold * (0.9 + Math.random() * 0.2);
  const right = ((Math.random() * 2 - 1) * 0.0052 + 0.0016) * (1 - 0.35 * g.zoom) * hold;
  r.x += right;
  r.restX += right * 0.35;
  r.y += up;
  r.restY += up * 0.2;
  g.bloom = Math.min(0.014, g.bloom + 0.0042 * hold);
  s.back.x -= 0.016;
  s.back.v -= 0.75;
  s.pitch.x += 0.026 - 0.013 * g.zoom;
  s.pitch.v += 1.55 - 0.85 * g.zoom;
  s.roll.v += Math.random() * 1.5 - 0.55;
}

export function updateView(g, dt, aim) {
  const t = g.clock,
    r = g.recoil,
    s = g.springs;
  r.x = damp(r.x, r.restX, 8.5, dt);
  r.y = damp(r.y, r.restY, 8.5, dt);
  const x = damp(r.currentX, r.x, 42, dt),
    y = damp(r.currentY, r.y, 42, dt);
  g.yaw += x - r.currentX;
  g.pitch = clamp(g.pitch - y + r.currentY, -1.25, 1.25);
  r.currentX = x;
  r.currentY = y;
  const want = aim && g.sprint <= 0.5 && (!g.reloading || g.reloadEnd - t <= 0.12);
  g.aimTime = clamp(g.aimTime + dt / (want ? 0.19 : -0.15), 0, 1);
  const a = (g.zoom = g.aimTime * g.aimTime * (3 - 2 * g.aimTime));
  g.shake *= Math.exp(-dt * 6);
  const sx = 0.01 * g.shake * (Math.sin(t * 71) + 0.5 * Math.sin(t * 39));
  const sy = 0.01 * g.shake * (Math.sin(t * 83 + 1) + 0.5 * Math.sin(t * 47 + 2));
  g.camera.makeRotationFromEuler(new Euler(g.pitch + sy, g.yaw + sx, 0, 'YXZ')).setPosition(g.eye);
  g.forward.set(0, 0, 1).transformDirection(g.camera);
  g.bloom *= Math.exp(-dt * 5.5);
  const speed = Math.hypot(g.velocity.x, g.velocity.z);
  g.spread =
    ((0.0075 + speed * 0.0026 + (g.grounded ? 0 : 0.018) + g.bloom) * (1 - a) + 0.001 + g.bloom * 0.12) *
    (g.crouch ? 0.72 : 1);

  const per = 0.0183 / Math.max(dt, 0.001);
  const lagX = s.x.advance(dt, clamp(g.turnX * per, -0.05, 0.05));
  const lagY = s.y.advance(dt, clamp(g.turnY * per, -0.05, 0.05));
  if (dt) g.turnX = g.turnY = 0;
  const hip = 1 - a,
    loose = hip * 0.9 + 0.1,
    run = g.sprint,
    lean = g.lean * hip;
  const bob = Math.sin(g.walk) * g.stride * loose;
  const breath = (Math.sin(t * 1.7) + 0.35 * Math.sin(t * 0.73 + 1)) * hip;
  const pitch = -0.00168 * a + 0.0036 * breath - s.pitch.advance(dt) + lagY * 0.7 * loose - run * 0.16;
  const yaw = 0.00166 * a + lagX * 0.8 * loose - run * 0.42;
  const roll =
    -0.17463 * a +
    lagX * 1.6 * loose +
    0.012 * bob +
    s.roll.advance(dt) * (0.25 + 0.75 * hip) +
    run * 0.26 -
    0.04 * lean;
  const gun = new Matrix4().makeRotationFromEuler(new Euler(pitch, yaw, roll, 'YXZ'));
  return gun.setPosition(
    -0.12205 * a + 0.011 * bob - 0.45 * lagX * loose - 0.05 * run - 0.006 * lean,
    0.14275 * a -
      0.007 * Math.cos(g.walk * 2) * g.stride * loose +
      0.35 * lagY * loose +
      0.003 * breath +
      s.height.advance(dt) * (0.35 + 0.65 * hip) +
      clamp(-g.velocity.y, -4, 5) * 0.0042 * hip -
      0.075 * run,
    -0.1 * a + s.back.advance(dt) * (0.6 + 0.4 * hip),
  );
}

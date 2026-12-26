export const targetHz = 30;
export const frameMs = 1000 / targetHz;
export const shutterDegrees = 180;
export const exposureSeconds = shutterDegrees / (360 * targetHz);

// Phase-lock to presentation deadlines, not a rounded millisecond timer.
// A late callback consumes its missed slots, never a burst of catch-up draws.
export class FramePacer {
  constructor(unlocked = false) {
    this.unlocked = unlocked;
  }
  next = null;
  last = null;
  reset() {
    this.next = this.last = null;
  }
  take(now) {
    if (this.next === null) {
      this.last = now;
      this.next = now + frameMs;
      return 0;
    }
    if (this.unlocked) {
      // RAF limits display speed. Keep simulation time tied to elapsed time
      // even when a full GPU queue forces us to skip callbacks.
      const elapsed = now - this.last;
      if (elapsed <= 0) return null;
      this.last = now;
      return Math.min(0.1, elapsed / 1000);
    }
    const late = now - this.next;
    // Fractional refresh periods and sub-ms RAF timestamp rounding.
    if (late < -0.65 || now - this.last < frameMs * 0.56) return null;
    const slots = 1 + Math.floor((late + 0.65) / frameMs);
    this.next += slots * frameMs;
    this.last = now;
    // Keep absolute phase through short stalls, including 59.94 Hz displays.
    return Math.min(3, slots) / targetHz;
  }
}

// Subdivide slow frames to keep physics steps at or below 1/60 s.
// Faster displays use the actual interval and never speed up the tour.
export function advanceRange(game, tour, dt, aspect, keys, aim) {
  const steps = Math.max(1, Math.ceil(dt * 60 - 1e-7));
  let event = null;
  for (let i = 0; i < steps; i++) {
    if (tour) event = tour.step(dt / steps, aspect) ?? event;
    else {
      if (dt) game.move(dt / steps, keys);
      game.update(dt / steps, aspect, aim);
    }
  }
  return event;
}

export function shutterScale(elapsed, unlocked = false) {
  if (!(elapsed > 0 && elapsed <= 0.11)) return 0;
  return unlocked ? shutterDegrees / 360 : Math.min(1, exposureSeconds / elapsed);
}

// Intervals between submitted frames include skipped animation callbacks.
export class FrameHistory {
  constructor() {
    this.values = [];
    this.reset();
  }
  reset() {
    this.values.length = 0;
    this.last = null;
    this.total = 0;
    this.count = 0;
  }
  sample(now) {
    const delta = this.last === null ? 0 : now - this.last;
    this.last = now;
    if (delta <= 0) return;
    if (this.values.length === 144) this.values.shift();
    this.values.push(delta);
    this.total += delta;
    this.count++;
    if (this.total < 400) return;
    const ms = this.total / this.count;
    this.total = 0;
    this.count = 0;
    return { ms, fps: 1000 / ms };
  }
}

export function createMonitor(root) {
  const canvas = root.querySelector('canvas'),
    ctx = canvas.getContext('2d');
  const stats = new FrameHistory();
  const fps = root.querySelector('[data-fps]'),
    ms = root.querySelector('[data-ms]');
  let limit = frameMs;
  let lastPlot = 0;
  function draw() {
    const w = canvas.width,
      h = canvas.height;
    const top = Math.max(1.5 * limit, (Math.ceil(Math.max(...stats.values) / (limit / 2)) * limit) / 2);
    const y = (v) => h - 2 - (v / top) * (h - 5);
    const target = y(limit);
    ctx.clearRect(0, 0, w, h);
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = '#f4cd806e';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, target);
    ctx.lineTo(w, target);
    ctx.stroke();
    ctx.setLineDash([]);
    const path = new Path2D();
    stats.values.forEach((value, i) => path.lineTo(((144 - stats.values.length + i) * w) / 143, y(value)));
    ctx.lineWidth = 2.5;
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#68e4ce';
    ctx.stroke(path);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, w, target);
    ctx.clip();
    ctx.strokeStyle = '#ffb347';
    ctx.stroke(path);
    ctx.restore();
    path.lineTo(w, h);
    path.lineTo(((144 - stats.values.length) * w) / 143, h);
    path.closePath();
    ctx.fillStyle = '#66efce1a';
    ctx.fill(path);
    root.querySelector('[data-budget]').style.top = (100 * target) / h + '%';
  }
  function update(now, running) {
    if (!running) {
      if (stats.last !== null) {
        stats.reset();
        fps.textContent = '—';
        ms.textContent = 'Paused';
      }
      return;
    }
    const reading = stats.sample(now);
    if (reading) {
      fps.textContent = reading.fps.toFixed(0);
      ms.textContent = reading.ms.toFixed(1) + ' ms';
    }
    if (stats.values.length && now - lastPlot > 65) {
      draw();
      lastPlot = now;
    }
    return reading;
  }
  update.setUnlocked = (enabled) => {
    stats.reset();
    stats.values.length = 0;
    limit = enabled ? 1000 / 60 : frameMs;
    root.querySelector('[data-budget]').textContent = limit.toFixed(1);
    root.title = 'Frame time history. Amber marks frames over ' + limit.toFixed(1) + ' ms. H to hide.';
    fps.textContent = '—';
    ms.textContent = '— ms';
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  };
  document.addEventListener('visibilitychange', () => stats.reset());
  return update;
}

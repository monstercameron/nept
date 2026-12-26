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
  const limit = 1000 / 60;
  let lastPlot = 0;
  function draw() {
    const w = canvas.width,
      h = canvas.height;
    const top = Math.max(33.333, Math.ceil(Math.max(...stats.values) / 16.667) * 16.667);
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
  document.addEventListener('visibilitychange', () => stats.reset());
  return update;
}

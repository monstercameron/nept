// From demo/ run node tools/quality/particle-history.mjs [--strict] [--analytic] [--baseline].
// Compare the effect of a known puff before and after display history. Replay
// the same ray phases without the puff to subtract the changing background.
import assert from 'node:assert/strict';
import { Vector3 } from 'three';
import { openRange, Shoothouse, assets } from '../range-native.mjs';

const width = 640,
  height = 360,
  pixels = width * height;
const warmup = 56,
  duration = 12,
  tail = 8;
const disableResolve = process.argv.includes('--analytic');
const strict = process.argv.includes('--strict');
const game = new Shoothouse(assets);
game.update(0, width / height);
game.frame.set([width, height], 68);

// Smoke alone, with no flash or moving geometry to invalidate history for it.
// The particle is removed abruptly to expose any residual trail.
const puff = {
  kind: 39,
  origin: new Vector3(-0.28, 0.32, 1.55),
  v: new Vector3(0.79, 0.13, 0),
  time: 1,
  life: 0.8,
  size: 0.11,
};

async function measure(mask) {
  let targets;
  const { renderer } = await openRange(width, height, {
    disableResolve,
    capture(t) {
      targets = t;
    },
    transformShader(code) {
      if (mask) return code;
      const before = 'select(disagreement,-2.,overlay)';
      if (!process.argv.includes('--baseline'))
        assert(code.includes(before), 'Missing transient coverage marker');
      return code.replace(before, 'disagreement');
    },
  });
  const { device } = renderer;
  const bytes = pixels * 8;
  const read = device.createBuffer({
    size: 2 * bytes,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  async function capture() {
    const encoder = device.createCommandEncoder();
    for (let i = 0; i < 2; i++) {
      encoder.copyTextureToBuffer(
        { texture: targets[6 + i] },
        { buffer: read, offset: i * bytes, bytesPerRow: width * 8 },
        [width, height],
      );
    }
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Float16Array(read.getMappedRange().slice(0));
    read.unmap();
    return data;
  }
  const clean = [];
  const footprint = new Uint8Array(pixels);
  const frames = [];
  let peakOutside = 0;
  try {
    for (const smoke of [false, true]) {
      renderer.restart();
      for (let t = -warmup; t < duration + tail; t++) {
        game.frame[67] = 1 + t / 60;
        const fx = smoke && t >= 0 && t < duration ? [puff] : [];
        renderer.draw(game.frame, game.transforms, 0, { fx });
        if (t < 0) {
          if (t % 6 === 0) await device.queue.onSubmittedWorkDone();
          continue;
        }
        const data = await capture();
        if (!smoke) {
          clean.push(data);
          continue;
        }
        const background = clean[t];
        let signal = 0,
          error = 0,
          trail = 0,
          affected = 0,
          covered = 0;
        for (let p = 0; p < pixels; p++) {
          const base = p * 4;
          const overlay = data[base + 3] < -1.5;
          if (overlay) covered++;
          let rgb = 0,
            delta = 0,
            residual = 0;
          for (let i = base; i < base + 3; i++) {
            const current = data[i] - background[i];
            const filtered = data[i + 4 * pixels] - background[i + 4 * pixels];
            rgb += current * current;
            delta += (filtered - current) ** 2;
            residual += filtered * filtered;
          }
          if (rgb > 3 * (4 / 255) ** 2) {
            affected++;
            signal += rgb;
            error += delta;
            footprint[p] = 1;
          }
          if (footprint[p]) trail += residual;
          // A wide border never overlaps the smoke or its spatial filter.
          if (p % width < width * 0.2 || p % width > width * 0.8)
            peakOutside = Math.max(peakOutside, residual);
        }
        assert(Number.isFinite(signal + error + trail + peakOutside));
        if (t < duration) assert(affected > 100, 'Puff missing from the current image');
        if (t >= duration) assert.equal(affected, 0, 'Inputs still differ after clearing the puff');
        if (mask) assert.equal(covered > 0, t < duration, 'Unexpected particle coverage');
        frames.push({ affected, signal, error, trail });
      }
    }
    const count = footprint.reduce((s, n) => s + n, 0);
    const rms = (v, n) => 255 * Math.sqrt(v / (3 * n));
    const active = frames.slice(0, duration);
    const sum = (key) => active.reduce((s, row) => s + row[key], 0);
    return {
      firstSignal: rms(active[0].signal, active[0].affected),
      firstError: rms(active[0].error, active[0].affected),
      movingError: rms(sum('error'), sum('affected')),
      trail: frames.slice(duration).map((r) => rms(r.trail, count)),
      footprint: count,
      outsidePeak: 255 * Math.sqrt(peakOutside / 3),
    };
  } finally {
    read.destroy();
    device.destroy();
  }
}

const baseline = await measure(false);
if (process.argv.includes('--baseline')) {
  console.log(JSON.stringify({ width, height, warmup, duration, tail, disableResolve, baseline }, null, 2));
  assert(!strict, 'Strict comparison requires the candidate');
  process.exit(0);
}
const candidate = await measure(true);
console.log(
  JSON.stringify({ width, height, warmup, duration, tail, disableResolve, baseline, candidate }, null, 2),
);
assert.equal(candidate.footprint, baseline.footprint);
assert(Math.abs(candidate.firstSignal - baseline.firstSignal) < 0.01);
if (strict) {
  assert(candidate.firstError < baseline.firstError * 0.25, 'Slow arrival');
  assert(candidate.movingError < baseline.movingError * 0.25, 'Motion smeared');
  assert(candidate.trail[0] < baseline.trail[0] * 0.25, 'Smoke lingered');
  assert(candidate.outsidePeak < 0.1, 'Unrelated pixels changed');
}

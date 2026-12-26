import assert from 'node:assert/strict';

export const lead = 8;
export const motion = 24;
export const tail = 16;

function rms() {
  let n = 0,
    sum = 0;
  return {
    add(x) {
      assert(Number.isFinite(x));
      sum += x * x;
      n++;
    },
    result(name) {
      assert(n > 0, 'Missing coverage for ' + name);
      return { samples: n, rms: Math.sqrt(sum / n) };
    },
  };
}

// Construct masks only from the dense visibility replay. Samples at t and t-8
// must both be wood, but the prop may have crossed the pixel in between.
export function trailScore(reference, replay) {
  assert.equal(reference.length, lead + motion + tail);
  assert.equal(replay.length, reference.length);
  const size = reference[0].luma.length;
  for (const [i, row] of reference.entries()) {
    assert.equal(row.shadow.length, size);
    assert.equal(row.luma.length, size);
    assert.equal(replay[i].length, size);
  }
  const bins = Object.fromEntries(
    ['lit', 'dark', 'moving', 'after8', 'after16', 'steady'].map((k) => [k, rms()]),
  );
  let footprint = 0,
    steadyPixels = 0;
  for (let j = 0; j < size; j++) {
    let lo = Infinity,
      hi = -Infinity,
      affected = false;
    for (let i = 0; i < reference.length; i++) {
      const shadow = reference[i].shadow[j];
      // Negative sentinel means the wood is hidden or on a silhouette.
      lo = Math.min(lo, shadow);
      hi = Math.max(hi, shadow);
      if (i < lead || i >= lead + motion || shadow < 0) continue;
      const prior = reference[i - lead].shadow[j];
      if (prior < 0 || Math.abs(shadow - prior) < 0.08) continue;
      affected = true;
      const delta = replay[i][j] - reference[i].luma[j];
      bins.moving.add(delta);
      bins[shadow < prior ? 'lit' : 'dark'].add(delta);
    }
    if (affected) {
      footprint++;
      for (const k of [8, 16]) {
        const i = lead + motion + k - 1;
        if (reference[i].shadow[j] >= 0) bins['after' + k].add(replay[i][j] - reference[i].luma[j]);
      }
    }
    if (lo >= 0 && hi - lo < 0.02) {
      steadyPixels++;
      for (let i = lead; i < replay.length; i++) bins.steady.add(replay[i][j] - replay[i - 1][j]);
    }
  }
  return {
    footprint,
    steadyPixels,
    ...Object.fromEntries(Object.entries(bins).map(([k, v]) => [k, v.result(k)])),
  };
}

export function passesTrailCheck(base, trial, bottle) {
  for (const key of ['lit', 'dark', 'moving', 'after8', 'after16', 'steady']) {
    assert(base[key].samples >= 100, 'Insufficient ' + key + ' samples');
    assert.equal(base[key].samples, trial[key].samples);
  }
  return (
    base.moving.rms > 0 &&
    trial.moving.rms <= base.moving.rms * (bottle ? 0.75 : 1) &&
    trial.after8.rms <= base.after8.rms &&
    trial.steady.rms <= base.steady.rms + 0.1
  );
}

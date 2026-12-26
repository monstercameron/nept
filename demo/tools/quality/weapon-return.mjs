// Native diagnostic only. Replay real tour poses, then freeze each one.
// Keep the beam, pose and surface lighting common to all comparisons.
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { InteractiveRange } from '../../src/range/gameplay.js';
import { createRangePhysics } from '../../src/range/physics.js';
import { advanceRange } from '../../src/range/performance.js';
import { RangeTour } from '../../src/range/tour.js';

const tag = process.argv[2];
assert(/^[a-zA-Z0-9_-]+$/.test(tag ?? ''), 'Expected a fresh output tag');
const dir = '.research/range-quality/' + tag;
mkdirSync('.research/range-quality', { recursive: true });
mkdirSync(dir);
const width = 960,
  height = 540,
  pixels = width * height;
const frames = new Set([54.33, 56.63, 56.9, 57.23, 58.6, 59.53].map((t) => Math.round(t * 30)));
const modes = ['live', 'none', 'reach', 'reach32', 'dense', 'dense5'];
const values = new Float32Array(4);
const warmup = 24;

// One complete sum over the same 128 emitter samples. Visibility is checked
// independently for every accepted sample. The only optional bias here is
// the production support window, so we can measure the impact of that window.
const reference = `
fn allBeamReturns(origin:vec3f,n:vec3f,window:bool)->vec3f {
  var result=vec3f(0);
  for(var j=0u;j<128u;j++){
    let s=returnsIn[j];
    let d=s.location.xyz-origin;
    let d2=dot(d,d);
    let cosA=dot(n,d);
    let cosB=-dot(s.normal.xyz,d);
    if cosA<=0.||cosB<=0.||d2<=.0001 {continue;}
    if window && d2>=s.normal.w {continue;}
    let dist=sqrt(d2);
    let hit=rangeHit(origin,d/dist,dist-.003,true);
    if hit.ids.x!=0u {continue;}
    let fade=select(1.,1.-smoothstep(.32*s.normal.w,s.normal.w,d2),window);
    result+=s.flux.rgb*(fade*cosA*cosB/(d2*(d2+s.location.w)));
  }
  return result/128.;
}
`;

function transformShader(code) {
  // A copy of the shipping gather with only the support window removed.
  // Use an adjacent interleaved set of 16 for the two-reservoir control.
  const start = code.indexOf('fn connectReturns(');
  const end = code.indexOf('@compute', start);
  assert(start >= 0 && end > start);
  const gather = code.slice(start, end);
  const wide = gather
    .replace('fn connectReturns(', 'fn longReturns(')
    .replace('||d2>=s.normal.w', '')
    .replace('1.-smoothstep(.32*s.normal.w,s.normal.w,d2)', '1.');
  assert(!wide.includes('s.normal.w'), 'Unexpected return support code');
  const marker = 'let energy=connectReturns(p+n*.005,n,i*104729u);';
  assert(code.includes(marker) && code.includes('transportMode:vec4f,'));
  return (code + wide + reference)
    .replace('transportMode:vec4f,', 'transportMode:vec4f, probeReturn:vec4f,')
    .replace(
      marker,
      `
      let mode=u32(f.probeReturn.x);
      let origin=p+n*.005;
      let seed=i*104729u;
      var energy=vec3f(0);
      if id!=0u || mode==0u || f.beamOrigin.w==0. || f.transportMode.z>0. {
        energy=connectReturns(origin,n,seed);
      }else if mode==2u || mode==3u {
        energy=longReturns(origin,n,seed);
        if mode==3u {energy=.5*(energy+longReturns(origin,n,seed^4u));}
      }else if mode>=4u {
        energy=allBeamReturns(origin,n,mode==5u);
      }
    `,
    );
}

process.env.RANGE_CLOTH = '1';
const { assets, openRange, python } = await import('../range-native.mjs');
let seed = 23,
  targets;
Math.random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
const game = new InteractiveRange(assets);
game.physics = await createRangePhysics(game);
const tour = new RangeTour(game, 23);
const { renderer } = await openRange(width, height, {
  values,
  transformShader,
  articulated: true,
  capture(t) {
    targets = t;
  },
});
const { device } = renderer;
game.cloth = renderer.cloth;
renderer.cloth.track((pose) => game.updateBannerCollision(pose));
const bytes = 8 * pixels;
const read = device.createBuffer({
  size: 3 * bytes,
  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});

async function capture(mode, label, beam = true) {
  renderer.restart();
  // Suppress transient effects including lingering sparks. Keep the live
  // animation, zoom, switches, exposure and pose. Reset phases in every arm.
  const frame = game.frame.slice();
  assert.equal(frame[75], 4095);
  assert.equal(frame[76], 1);
  frame[76] = Number(beam);
  frame[70] = frame[77] = 0;
  const state = { zoom: game.zoom };
  for (let i = 0; i < warmup; i++) {
    // Only the final frame is scored. Instant returns never feed back into
    // the surface cache. Use identical live history in the lead-in.
    values[0] = i === warmup - 1 ? modes.indexOf(mode) : 0;
    renderer.draw(frame, game.transforms, 0, state);
    if (i % 6 === 5) await device.queue.onSubmittedWorkDone();
  }
  values[0] = 0;
  const encoder = device.createCommandEncoder();
  // First coverage plane for geometry and incident light. DisplayNow has
  // both samples, tone mapping and bloom, before temporal filtering.
  for (const [j, k] of [0, 3, 6].entries()) {
    encoder.copyTextureToBuffer(
      { texture: targets[k] },
      { buffer: read, offset: j * bytes, bytesPerRow: width * 8 },
      [width, height],
    );
  }
  device.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const raw = read.getMappedRange().slice(0);
  read.unmap();
  const [pos, light, display] = [0, 1, 2].map((j) => new Float16Array(raw, j * bytes, 4 * pixels));
  if (beam && (mode === 'live' || mode === 'dense' || mode === 'reach32')) {
    execFileSync(
      python,
      [
        '-c',
        `
import numpy as np,sys
from PIL import Image
rgb=np.frombuffer(sys.stdin.buffer.read(),dtype='<f2').reshape(${height},${width},4)[:,:,:3]
Image.fromarray(np.rint(255*np.clip(rgb.astype('f'),0,1)).astype('uint8')).save(sys.argv[1])
`,
        dir + '/' + label + '-' + mode + '.png',
      ],
      { input: new Uint8Array(raw, bytes * 2), maxBuffer: bytes },
    );
  }
  return { pos, light, display };
}

function score(samples, sights) {
  const { dense, none } = samples;
  const metrics = {};
  for (const [name, s] of Object.entries(samples)) {
    let count = 0,
      signal = 0,
      loss = 0,
      level = 0,
      image = 0,
      scenePeak = 0,
      dark = 0;
    for (let i = 0; i < pixels; i++) {
      const p = 4 * i;
      for (let c = p; c < p + 4; c++) assert.equal(s.pos[c], dense.pos[c], 'Geometry changed between arms');
      if (dense.pos[p + 3] !== 1) {
        for (let c = p; c < p + 3; c++)
          scenePeak = Math.max(scenePeak, Math.abs(s.light[c] - dense.light[c]));
        continue;
      }
      const x = ((i % width) + 0.5) / width,
        y = (Math.floor(i / width) + 0.5) / height;
      if (sights && (Math.abs(x - 0.5) > 0.075 || y < 0.38 || y > 0.65)) continue;
      count++;
      let peak = 0;
      for (let c = p; c < p + 3; c++) {
        signal += (dense.light[c] - none.light[c]) ** 2;
        loss += (s.light[c] - dense.light[c]) ** 2;
        level += s.display[c];
        peak = Math.max(peak, s.display[c]);
        image += (s.display[c] - dense.display[c]) ** 2;
      }
      if (peak < 8 / 255) dark++;
    }
    assert.equal(scenePeak, 0, 'A weapon-only change affected lighting on another surface');
    if (!count) return null;
    const rms = (sum) => Math.sqrt(sum / (3 * count));
    const row = {
      count,
      signal: rms(signal),
      error: rms(loss),
      displayRms: 255 * rms(image),
      meanRGB: (255 * level) / (3 * count),
      darkFraction: dark / count,
      scenePeak,
    };
    assert(Object.values(row).every(Number.isFinite));
    metrics[name] = row;
  }
  return metrics;
}

function summarize(poses) {
  function mean(region) {
    const rows = poses.map((pose) => pose[region]).filter(Boolean);
    assert(rows.length > 0, 'Missing samples for ' + region);
    return Object.fromEntries(
      modes.map((name) => [name, rows.reduce((s, row) => s + row[name].displayRms, 0) / rows.length]),
    );
  }
  const gun = mean('gun');
  const sights = mean('sights');
  const candidates = ['reach', 'reach32'].filter(
    (name) => sights.live >= 1 && sights[name] <= 0.75 * sights.live && gun[name] <= gun.live,
  );
  return { gun, sights, candidates };
}

try {
  const report = { width, height, warmup, seed: 23, poses: {} };
  for (let i = 0; i <= Math.max(...frames); i++) {
    advanceRange(game, tour, i ? 1 / 30 : 0, width / height);
    game.frame.set([width, height], 68);
    renderer.draw(game.frame, game.transforms, 0, game);
    if (i % 6 === 0) await device.queue.onSubmittedWorkDone();
    if (!frames.has(i)) continue;
    const label = (i / 30).toFixed(3);
    // The first reset comes from motion. Give it the same stationary
    // predecessor as the other arms before taking any measurements.
    await capture('none', label);
    if (i === Math.round(56.9 * 30)) {
      // No transient and no flashlight means the return buffer still holds
      // the previous frame. It must not be added to any current receiver.
      const off = await capture('live', label, false);
      await capture('reach', label);
      const control = await capture('live', label, false);
      assert.deepEqual(off.light, control.light, 'Inactive beam changed incident light');
      assert.deepEqual(off.display, control.display, 'Inactive beam changed displayed light');
      report.flashlightOff = { label, matchingPixels: pixels };
    }
    const samples = {};
    for (const mode of modes) samples[mode] = await capture(mode, label);
    const gun = score(samples, false);
    assert(gun && gun.live.count > 500);
    const sights = game.zoom > 0.9 ? score(samples, true) : null;
    if (game.zoom > 0.9) assert(sights && sights.live.count > 100);
    report.poses[label] = { zoom: game.zoom, gun, sights };
    console.log(
      label,
      'gun signal',
      gun.live.signal,
      'display RMS',
      gun.live.displayRms,
      gun.reach.displayRms,
      gun.reach32.displayRms,
    );
    writeFileSync(dir + '/metrics.json', JSON.stringify(report, null, 2) + '\n');
  }
  assert.equal(Object.keys(report.poses).length, frames.size);
  assert(
    Object.values(report.poses).some((p) => p.gun.live.signal > 0),
    'No beam response in any pose',
  );
  report.meanDisplayRms = summarize(Object.values(report.poses));
  console.log(report.meanDisplayRms);
  writeFileSync(dir + '/metrics.json', JSON.stringify(report, null, 2) + '\n');
} finally {
  read.destroy();
  game.physics.dispose();
  device.destroy();
}

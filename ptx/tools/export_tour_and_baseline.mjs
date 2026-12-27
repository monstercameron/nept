// Export exact Seed-23 Range 20 trajectory (3600 frames) + capture WebGPU 1920x1080
// ground-truth reference PNGs + measure live WebGPU baseline FPS/GPU ms on this machine.
// Run from NePT-WebGPU/demo: node ../ptx/tools/export_tour_and_baseline.mjs
import { mkdirSync, writeFileSync, openSync, writeSync, closeSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';
import { InteractiveRange } from '../../demo/src/range/gameplay.js';
import { createRangePhysics } from '../../demo/src/range/physics.js';
import { RangeTour } from '../../demo/src/range/tour.js';
import { replayEffects } from '../../demo/tools/quality/replay-effects.mjs';
import { tourProfile } from '../../demo/tools/quality/tour-profile.mjs';
import { Transients } from '../../demo/src/range/transients.js';

const ptxDir = resolve(process.cwd(), '../ptx');
const buildDir = resolve(ptxDir, 'build');
const refDir = resolve(buildDir, 'webgpu_ref');
mkdirSync(refDir, { recursive: true });

process.env.RANGE_CLOTH = '1';
const { assets, openRange, python } = await import('../../demo/tools/range-native.mjs');

const width = 1920;
const height = 1080;
const totalFrames = Number(process.env.EXPORT_FRAMES || '3600');
const captureFrames = new Set([0, 4, 30, 60, 180, 300, 600, 1140, 1500, 2080, 2700, 3300]);
const benchFrames = Number(process.env.BENCH_FRAMES || '300');

let seed = 23;
Math.random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;

const game = new InteractiveRange(assets);
game.physics = await createRangePhysics(game);
const tour = new RangeTour(game, 23);

const numGroups = game.groups.length;
console.log(`Range 20: ${numGroups} groups, ${game.data.vertices} base verts, exporting ${totalFrames} frames...`);

// Record exact cloth events during simulation
let curEvents = [];
function rec(type) {
  return (...args) => {
    if (type === 'reset') curEvents.push({ type: 0, data: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] });
    else if (type === 'shoot') {
      const [p, dir, power] = args;
      curEvents.push({
        type: 1,
        data: [p.x, p.y, p.z, 0.44, dir.x, dir.y, dir.z, 162 * power, 1, 0, 0.44],
      });
    } else if (type === 'push') {
      const [p, reach, power, inner = 0, outer = reach] = args;
      curEvents.push({
        type: 2,
        data: [p.x, p.y, p.z, reach, 0, 0, 0, Math.min(195, power * 1.1), 0, inner, outer],
      });
    }
  };
}
game.cloth = { shoot: rec('shoot'), push: rec('push'), reset: rec('reset') };

// Pre-simulate all frames and pack binary tour_seed23.bin
// Format:
//   Header (32 bytes): magic 'NT23', version=1, totalFrames, numGroups, width, height, pad, pad
//   Per frame (variable length, also write an offset table of totalFrames uint64s right after header):
//     frame[84] (336 bytes)
//     transforms[numGroups * 20] (numGroups * 80 bytes)
//     fxCount (u32), fxLights (u32), fxWaves (u32), clothEventCount (u32)
//     zoom (f32), clock (f32), lastShot (f32), pad (f32)
//     fxData[fxCount * 16 floats] (fxCount * 64 bytes)
//     clothEvents[clothEventCount * 12 floats] (type as u32 + 11 floats = 48 bytes each)
const fxPacker = new Transients();
const poseData = new Float32Array(assets.poses);
const framesData = [];
let shots = 0;

for (let i = 0; i < totalFrames; i++) {
  curEvents = [];
  if (tour.step(i ? 1 / 60 : 0, 16 / 9)) shots++;
  game.frame.set([width, height], 68);
  const frame = game.frame.slice();
  const transforms = game.transforms.slice();
  const fxSnap = replayEffects(game);

  // Pack transients identically to renderer.js!
  const tmpParams = new Float32Array(168);
  tmpParams.set(frame);
  const batch = fxPacker.pack(tmpParams, poseData, fxSnap);
  framesData.push({
    frame,
    transforms,
    fxSnap,
    fxBatch: batch.slice(),
    fxCount: fxPacker.count,
    fxLights: fxPacker.lights,
    fxWaves: fxPacker.waves,
    zoom: fxSnap.zoom ?? 0,
    clock: fxSnap.clock ?? frame[67],
    lastShot: fxSnap.lastShot ?? -10,
    events: curEvents,
  });
}
game.physics.dispose();
console.log(`Simulated ${totalFrames} frames (${shots} shots). Writing tour_seed23.bin...`);

const tourPath = resolve(buildDir, 'tour_seed23.bin');
const fd = openSync(tourPath, 'w');
const hdr = Buffer.alloc(32);
hdr.write('NT23', 0, 4, 'ascii');
hdr.writeUInt32LE(1, 4);
hdr.writeUInt32LE(totalFrames, 8);
hdr.writeUInt32LE(numGroups, 12);
hdr.writeUInt32LE(width, 16);
hdr.writeUInt32LE(height, 20);
writeSync(fd, hdr);

const offsets = new BigUint64Array(totalFrames);
let curOff = BigInt(32 + totalFrames * 8);
const frameChunks = [];
for (let i = 0; i < totalFrames; i++) {
  offsets[i] = curOff;
  const f = framesData[i];
  const meta = Buffer.alloc(32);
  meta.writeUInt32LE(f.fxCount, 0);
  meta.writeUInt32LE(f.fxLights, 4);
  meta.writeUInt32LE(f.fxWaves, 8);
  meta.writeUInt32LE(f.events.length, 12);
  meta.writeFloatLE(f.zoom, 16);
  meta.writeFloatLE(f.clock, 20);
  meta.writeFloatLE(f.lastShot, 24);
  meta.writeUInt32LE(0, 28);

  const evBuf = Buffer.alloc(f.events.length * 48);
  for (let k = 0; k < f.events.length; k++) {
    evBuf.writeUInt32LE(f.events[k].type, k * 48);
    for (let j = 0; j < 11; j++) evBuf.writeFloatLE(f.events[k].data[j], k * 48 + 4 + j * 4);
  }
  const chunk = Buffer.concat([
    Buffer.from(f.frame.buffer, f.frame.byteOffset, f.frame.byteLength),
    Buffer.from(f.transforms.buffer, f.transforms.byteOffset, f.transforms.byteLength),
    meta,
    Buffer.from(f.fxBatch.buffer, f.fxBatch.byteOffset, f.fxBatch.byteLength),
    evBuf,
  ]);
  frameChunks.push(chunk);
  curOff += BigInt(chunk.length);
}
writeSync(fd, Buffer.from(offsets.buffer));
for (const c of frameChunks) writeSync(fd, c);
closeSync(fd);
console.log(`Wrote ${tourPath} (${(Number(curOff) / (1024 * 1024)).toFixed(2)} MiB)`);

// Now run WebGPU reference capture + live benchmark!
let timer;
const { renderer, output } = await openRange(width, height, {
  shadowCrossings: true,
  nedoIterations: 2,
  articulated: true,
  motionBlur: true,
  pacer: { unlocked: true },
  traversal: 'direction+first',
  profile: (device, keys) => (timer = tourProfile(device, keys, totalFrames)),
});

const readBuf = renderer.device.createBuffer({
  size: width * height * 4,
  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});

function savePng(rawPath, outPath, isBgra) {
  execFileSync(
    python,
    [
      '-c',
      `import sys; from PIL import Image; data=open(sys.argv[1],'rb').read(); im=Image.frombytes('RGBA', (${width}, ${height}), data); b,g,r,a=im.split(); im=(Image.merge('RGB',(r,g,b)) if sys.argv[3]=='1' else im.convert('RGB')); im.save(sys.argv[2])`,
      rawPath,
      outPath,
      isBgra ? '1' : '0',
    ],
  );
}
const isBgra = navigator.gpu.getPreferredCanvasFormat().startsWith('bgra');
console.log('WebGPU canvas format:', navigator.gpu.getPreferredCanvasFormat());

const maxCapture = Math.max(...captureFrames);
const runLimit = Math.min(totalFrames, Math.max(benchFrames + 60, maxCapture + 1));
console.log(`Running WebGPU Range 20 reference up to frame ${runLimit} (capturing ${captureFrames.size} PNGs)...`);

let benchStart = 0;
let benchElapsed = 0;
let prevMask = 0;
for (let i = 0; i < runLimit; i++) {
  const f = framesData[i];
  for (const ev of f.events) {
    if (ev.type === 0) renderer.cloth.reset();
    else if (ev.type === 1)
      renderer.cloth.shoot(
        { x: ev.data[0], y: ev.data[1], z: ev.data[2] },
        { x: ev.data[4], y: ev.data[5], z: ev.data[6] },
        ev.data[7] / 162,
      );
    else if (ev.type === 2)
      renderer.cloth.push(
        { x: ev.data[0], y: ev.data[1], z: ev.data[2] },
        ev.data[3],
        ev.data[7] / 1.1,
        ev.data[9],
        ev.data[10],
      );
  }
  const mask = f.frame[75];
  timer.frame({ time: i / 60, mask, switched: mask !== prevMask, lamp: f.frame[76], flash: f.frame[70] });
  prevMask = mask;
  if (i === 60) {
    await renderer.device.queue.onSubmittedWorkDone();
    benchStart = performance.now();
  }
  renderer.draw(f.frame, f.transforms, 0, f.fxSnap);
  if (i % 6 === 5) await renderer.device.queue.onSubmittedWorkDone();
  if (i === 60 + benchFrames - 1) {
    await renderer.device.queue.onSubmittedWorkDone();
    benchElapsed = performance.now() - benchStart;
  }
  if (captureFrames.has(i)) {
    const enc = renderer.device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: output }, { buffer: readBuf, bytesPerRow: width * 4 }, [width, height]);
    renderer.device.queue.submit([enc.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    // Copy before unmap: unmapping detaches the mapped ArrayBuffer.
    const px = Buffer.from(new Uint8Array(readBuf.getMappedRange()).slice());
    readBuf.unmap();
    const rawPath = resolve(refDir, `frame_${String(i).padStart(4, '0')}.raw`);
    const pngPath = resolve(refDir, `frame_${String(i).padStart(4, '0')}.png`);
    writeFileSync(rawPath, px);
    savePng(rawPath, pngPath, isBgra);
    console.log(`Captured WebGPU reference frame ${i}`);
  }
}

await timer.save(refDir, { mode: 'webgpu_learned', width, height, frames: runLimit, shots });
const fps = (benchFrames * 1000) / benchElapsed;
console.log(`WebGPU Learned 1080p (${benchFrames} frames after 60 warmup): ${fps.toFixed(2)} FPS (${(benchElapsed / benchFrames).toFixed(3)} ms/frame)`);
writeFileSync(
  resolve(refDir, 'baseline_summary.json'),
  JSON.stringify({ width, height, benchFrames, elapsedMs: benchElapsed, fps, msPerFrame: benchElapsed / benchFrames }, null, 2),
);
readBuf.destroy();
renderer.device.destroy();
process.exit(0);

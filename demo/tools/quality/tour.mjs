import { advanceRange } from '../../src/range/performance.js';
import { createHash } from 'node:crypto';
import { tourProfile } from './tour-profile.mjs';
// Drive the actual one-minute game with a fixed clock. No substitute camera,
// scripted damage or prerendered frames. Native captures exclude the DOM HUD.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { InteractiveRange } from '../../src/range/gameplay.js';
import { createRangePhysics } from '../../src/range/physics.js';

const [tag = 'tour', rate = '60', res = '1280', start = '0', end = '60', source = 'src/range/renderer.js'] =
  process.argv.slice(2);
const { RangeTour, tourShots } = await import(pathToFileURL(source.replace(/renderer\.js$/, 'tour.js')));
const width = +res,
  height = Math.round((width * 9) / 16),
  dt = 1 / +rate;
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
let seed = 23;
Math.random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32;
let timer,
  priorMask = 0,
  native,
  output,
  renderer,
  device,
  read;
// Change only the transport kernel and keep all other game and camera code fixed.
const transportFile = process.env.TOUR_TRANSPORT;
const trial = transportFile && readFileSync(transportFile, 'utf8');
if (transportFile && !trial) throw Error('Empty trial transport shader');
function replaceTransport(code) {
  const original = readFileSync(new URL('./transport.wgsl', pathToFileURL(source)), 'utf8');
  const pos = code.indexOf(original);
  if (pos === -1 || code.indexOf(original, pos + 1) !== -1) throw Error('Expected one transport shader');
  return code.replace(original, () => trial);
}
const file = (k) => readFileSync('public/range/' + k);
if (width) {
  process.env.RANGE_CLOTH = '1';
  native = await import('../range-native.mjs');
  const factory = (await import(pathToFileURL(source))).createRangeRenderer;
  ({ output, renderer } = await native.openRange(
    width,
    height,
    {
      articulated: true,
      transformShader: trial ? replaceTransport : undefined,
      pacer: { unlocked: process.env.TOUR_MAX === '1' },
      motionBlur: process.env.TOUR_BLUR !== '0',
      profile: process.env.TOUR_PROFILE
        ? (device, keys) => (timer = tourProfile(device, keys, Math.ceil(rate * end) + 1))
        : undefined,
    },
    factory,
  ));
  device = renderer.device;
  read = device.createBuffer({
    size: Math.ceil(width / 64) * 256 * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
}
const game = new InteractiveRange(
  native?.assets ?? { data: JSON.parse(file('scene.json')), mesh: file('mesh.bin').buffer },
);
game.physics = await createRangePhysics(game);
const tour = new RangeTour(game, Number(process.env.TOUR_SEED ?? 23)),
  shots = [],
  focus = [],
  images = [];
let clothShots = 0,
  maxTurn = 0,
  maxTurnAt = 0,
  wall = Infinity;
game.cloth = {
  reset() {
    renderer?.cloth.reset();
  },
  push(...a) {
    renderer?.cloth.push(...a);
  },
  shoot(...a) {
    clothShots++;
    if (!process.env.NO_CLOTH_HITS) renderer?.cloth.shoot(...a);
  },
};
renderer?.cloth.track?.((pose) => game.updateBannerCollision(pose));
const times = process.env.TOUR_TIMES?.split(',').map(Number) ?? [
  0.9, 2.48, 2.56, 3, 5, 7.44, 9.4, 12, 14.7, 17.91, 18.17, 20.07, 21.92, 23.58, 26.36, 29.38, 31.56, 32.8,
  33.9, 34.34, 34.52, 34.6, 34.8, 35.25, 35.47, 35.6, 35.78, 36, 36.46, 36.95, 37.88, 39.07, 41.66, 43.34,
  45.56, 47.86, 49.68, 51.7, 54.48, 56.77, 58.6, 59.94, 60,
];
const saves = new Set(times.map((t) => Math.round(t * rate)));
async function capture(i) {
  const enc = device.createCommandEncoder();
  const pitch = Math.ceil(width / 64) * 256;
  enc.copyTextureToBuffer({ texture: output }, { buffer: read, bytesPerRow: pitch }, [width, height]);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const name = (i * dt).toFixed(3);
  writeFileSync(dir + '/' + name + '.raw', new Uint8Array(read.getMappedRange()));
  read.unmap();
  images.push(name);
}
const started = performance.now();
let drawn = 0,
  steps = 0;
for (let i = 0; i <= Math.round(rate * end); i++) {
  const a = game.yaw,
    b = game.pitch;
  if (renderer && tour.time + dt >= 60 - 1e-9) steps += renderer.cloth.steps;
  const event = advanceRange(game, tour, i ? dt : 0, 16 / 9);
  const speed = Math.hypot(Math.atan2(Math.sin(a - game.yaw), Math.cos(a - game.yaw)), b - game.pitch) / dt;
  if (i > 0 && speed > maxTurn) {
    maxTurn = speed;
    maxTurnAt = i * dt;
  }
  if (event) shots.push(event);
  if (!game.transforms.every(Number.isFinite) || !game.frame.every(Number.isFinite))
    throw Error('Invalid pose ' + i);
  for (const [x, y, z, w, h, l] of game.data.colliders) {
    if (y + h < -1.18 || y - h > game.eye.y + 0.14) continue;
    wall = Math.min(
      wall,
      Math.hypot(Math.max(0, Math.abs(game.eye.x - x) - w), Math.max(0, Math.abs(game.eye.z - z) - l)),
    );
  }
  if (i * dt >= 34 && i * dt <= 37)
    focus.push([i * dt, game.eye.x, game.eye.y, game.eye.z, game.yaw, game.pitch, game.zoom]);
  if (!renderer || i * dt < +start) continue;
  if (process.env.TOUR_LIT) game.frame[75] = 0;
  if (process.env.TOUR_BEAM !== undefined) game.frame[76] = Number(process.env.TOUR_BEAM);
  game.frame.set([width, height], 68);
  timer?.frame({
    time: i * dt,
    mask: game.frame[75],
    switched: priorMask !== game.frame[75],
    lamp: game.frame[76],
    flash: game.frame[70],
  });
  priorMask = game.frame[75];
  renderer.draw(game.frame, game.transforms, 0, game);
  drawn++;
  if (i % 6 === 0) await device.queue.onSubmittedWorkDone();
  if (saves.has(i) && !timer) await capture(i);
}
if (device) await device.queue.onSubmittedWorkDone();
const hits = shots.map(({ cue, id, hit }) => ({
  cue,
  id,
  seen: [...(hit?.seen ?? [])],
  impacts: hit?.impacts?.map(
    ({ id, distance, age, entrySpeed, exitSpeed, energyIn, energyOut, absorbed, impulse, graze }) => ({
      id,
      distance,
      age,
      entrySpeed,
      exitSpeed,
      energyIn,
      energyOut,
      absorbed,
      impulse: impulse.toArray(),
      graze,
    }),
  ),
  first: hit?.group?.id,
  ok: hit?.seen.has(id) ?? false,
}));
const summary = {
  tag,
  transportSHA256: trial ? createHash('sha256').update(trial).digest('hex') : undefined,
  rate: +rate,
  unlocked: process.env.TOUR_MAX === '1',
  motionBlur: process.env.TOUR_BLUR !== '0',
  width,
  height,
  drawn,
  clothSteps: steps + (renderer?.cloth.steps ?? 0),
  laps: tour.laps,
  seconds: (performance.now() - started) / 1000,
  maxTurn,
  maxTurnAt,
  wall,
  clothShots,
  fired: shots.length,
  onTarget: hits.filter((v) => v.ok).length,
  misses: hits.filter((v) => !v.ok),
};
console.log(summary);
await timer?.save(dir, summary);
writeFileSync(
  dir + '/tour.json',
  JSON.stringify({ summary, lights: tour.lights, hits, images, focus }, null, 2),
);
game.physics.dispose();
if (device) {
  device.destroy();
  execFileSync(native.python, [
    '-c',
    `
from pathlib import Path
from PIL import Image
for path in Path('${dir}').glob('*.raw'):
    im=Image.frombytes('RGBA',(${width},${height}),path.read_bytes(),'raw','${output.format.startsWith('bgra') ? 'BGRA' : 'RGBA'}',${Math.ceil(width / 64) * 256})
    im.convert('RGB').save(path.with_suffix('.png'),compress_level=2)
    path.unlink()
`,
  ]);
}
if (+end >= 60 && (shots.length !== tourShots.length || !tour.laps || clothShots < 2 || wall < 0.2))
  throw Error('Tour regression');
process.exit(0);

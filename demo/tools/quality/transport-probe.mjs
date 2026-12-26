// Read the transport field without dispatching any screen passes.
import { openRange, Shoothouse, assets } from '../range-native.mjs';
import { mkdirSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { vertexAreas } from './vertex-areas.mjs';
import { createHash } from 'node:crypto';
import { fingerprint, transportSettings } from './transport-settings.mjs';
import { denseTransport } from './dense-transport.mjs';
import { InteractiveRange } from '../../src/range/gameplay.js';
import { simulate } from './paths.mjs';

const [tag, source = 'src/range/renderer.js', mode = 'candidate', limit = '600', path = 'still', salt = '0'] =
  process.argv.slice(2);
const dense = mode.startsWith('dense');
const animated = mode.endsWith('motion');
const { scene, off } = transportSettings();
const field = process.env.TRANSPORT_FIELD ?? 'camera';
const primary = process.env.TRANSPORT_PRIMARY ?? 'live';
if ((!dense || animated) && (field !== 'camera' || primary !== 'live'))
  throw Error('Alternate readouts require a stationary dense solve');
if (!/^[a-z0-9_-]+$/i.test(tag ?? '')) throw Error('Expected a capture name');
const stride = Number(process.env.TRANSPORT_STRIDE ?? 4);
const repeats = animated && dense ? Number(process.env.TRANSPORT_REPEATS ?? 192) : 1;
if (
  !Number.isInteger(stride) ||
  stride < 1 ||
  !Number.isInteger(repeats) ||
  (animated && dense && repeats <= 24)
)
  throw Error('Invalid sample stride or dense solve length');
if (
  !['candidate', 'dense', 'motion', 'dense-motion'].includes(mode) ||
  !Number.isInteger(+limit) ||
  +limit < 1
)
  throw Error('Invalid measurement');
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
const url = pathToFileURL(source).href + '?lightingProbe';
const { createRangeRenderer } = await import(url);
const width = 128,
  height = 72;
let solved, vertices, meshHash;
const game = scene === 'range' ? new InteractiveRange(assets) : new Shoothouse(assets);
function pose(i) {
  simulate(game, path, i, width, height);
  game.frame[75] = off;
}
const options = {
  dense,
  articulated: scene === 'range',
  transportOnly: true,
  observe(buffer, mesh, count) {
    solved = buffer;
    vertices = count;
    meshHash = fingerprint(mesh);
    const area = vertexAreas(mesh, count);
    writeFileSync(dir + '/area.f32', new Uint8Array(area.buffer));
    const attribs = new Float32Array(mesh, 0, count * 12);
    const ids = new Uint32Array(count);
    for (let i = 0; i < count; i++) ids[i] = attribs[i * 12 + 3];
    writeFileSync(dir + '/group.u32', new Uint8Array(ids.buffer));
  },
};
if (dense) options.transformShader = (code) => denseTransport(code, Number(salt), field, primary);
const { renderer } = await openRange(width, height, options, createRangeRenderer);
const { device } = renderer;
const read = device.createBuffer({
  size: solved.size,
  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
for (let i = animated ? -128 : -24; i <= 0; i++) {
  pose(i);
  if (animated && !dense) {
    renderer.draw(game.frame, game.transforms);
    if (i % 8 === 0) await device.queue.onSubmittedWorkDone();
  }
}
const poseHash = createHash('sha256')
  .update(game.transforms)
  .update(game.frame.subarray(0, 68))
  .digest('hex');
const start = performance.now(),
  saved = [];
for (let i = 1; i <= Number(limit); i++) {
  const sample = animated
    ? (i - 1) % stride === 0 || i == +limit
    : [
        1,
        2,
        4,
        8,
        16,
        24,
        32,
        48,
        64,
        96,
        128,
        180,
        240,
        360,
        480,
        600,
        900,
        1200,
        1800,
        3600,
        +limit,
      ].includes(i);
  if (animated) {
    pose(i);
    if (dense) {
      if (!sample) continue;
      if (game.frame[70] || game.frame[79]) throw Error('Avoid impulses in motion reference');
      renderer.restart();
    }
  }
  for (let j = 0; j < repeats; j++) {
    renderer.draw(game.frame, game.transforms);
    if ((j + 1) % 8 === 0) await device.queue.onSubmittedWorkDone();
  }
  if (!sample) {
    if (i % 8 === 0) await device.queue.onSubmittedWorkDone();
    continue;
  }
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(solved, 0, read, 0, solved.size);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const mapped = read.getMappedRange();
  if (!new Float32Array(mapped).every(Number.isFinite)) throw Error('Non-finite irradiance');
  writeFileSync(dir + '/' + i + '.f32', new Uint8Array(mapped));
  read.unmap();
  saved.push(i);
  console.log(tag, i, ((performance.now() - start) / 1000).toFixed(2));
}
writeFileSync(
  dir + '/transport.json',
  JSON.stringify(
    {
      tag,
      source,
      mode,
      path,
      scene,
      off,
      field,
      primary,
      saved,
      salt,
      vertices,
      repeats,
      stride,
      meshHash,
      poseHash,
      kinds: game.groups.map((group) => group.kind),
      ...(dense && { reference: 'barycentric-v1', raysPerStep: 6, burnIn: 24 }),
    },
    null,
    2,
  ),
);
process.exit(0);

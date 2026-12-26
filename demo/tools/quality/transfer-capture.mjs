// Generate static indirect lighting for training and a disjoint test set.
// Reuse one GPU device and the same mesh. Restart transport for each mask.
import { openRange, assets } from '../range-native.mjs';
import { InteractiveRange } from '../../src/range/gameplay.js';
import { mkdirSync, writeFileSync } from 'node:fs';
import { trainingMasks, testMasks, freeze } from './transfer.mjs';
import { denseTransport } from './dense-transport.mjs';
import { vertexAreas } from './vertex-areas.mjs';
import { fingerprint } from './transport-settings.mjs';

const [tag, split, stepsText] = process.argv.slice(2);
const steps = Number(stepsText);
const frozen = process.env.TRANSFER_REUSE === '1';
const salt = { fit: 593621, holdout: 913109, repeat: 177117 }[split];
if (!/^[a-z0-9_-]+$/i.test(tag ?? '') || !Number.isInteger(salt) || !Number.isInteger(steps) || steps < 40)
  throw Error('Expected TAG fit|holdout|repeat STEPS (at least 40)');
if (assets.nedo) throw Error('Only frozen geometry is supported');
const dir = '.research/range-quality/' + tag + '/' + split;
mkdirSync(dir, { recursive: true });
const masks = split === 'fit' ? trainingMasks() : testMasks;
const game = new InteractiveRange(assets);
const poseHash = freeze(game, 128, 72);
let solved, camera, meshHash, vertices;
const { renderer } = await openRange(128, 72, {
  dense: true,
  articulated: true,
  transportOnly: true,
  transformShader: (code) => denseTransport(code, salt, 'camera', 'live', frozen),
  observeIndirect(buffer) {
    solved = buffer;
  },
  observe(buffer, mesh, count) {
    camera = buffer;
    meshHash = fingerprint(mesh);
    vertices = count;
    const area = vertexAreas(mesh, count);
    const attribs = new Float32Array(mesh, 0, count * 12);
    const ids = new Uint32Array(count);
    for (let i = 0; i < count; i++) ids[i] = attribs[i * 12 + 3];
    writeFileSync(dir + '/areas.f32', new Uint8Array(area.buffer));
    writeFileSync(dir + '/groups.u32', new Uint8Array(ids.buffer));
  },
});
const { device } = renderer;
const read = device.createBuffer({
  size: solved.size * 2,
  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
const start = performance.now();
for (const [j, off] of masks.entries()) {
  renderer.restart();
  game.frame[75] = off;
  let previousBatch;
  for (let i = 0; i < steps; i++) {
    renderer.draw(game.frame, game.transforms);
    if (i % 8 === 7) {
      // Keep a second batch ready while the GPU finishes the first one.
      // Both use the same ordered queue and one frozen pose. The final map
      // waits for the complete solve before changing the mask.
      const submitted = device.queue.onSubmittedWorkDone();
      if (!frozen) await submitted;
      else if (previousBatch) await previousBatch;
      previousBatch = submitted;
    }
  }
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(solved, 0, read, 0, solved.size);
  enc.copyBufferToBuffer(camera, 0, read, solved.size, camera.size);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  await previousBatch;
  const values = new Float32Array(read.getMappedRange());
  if (!values.every(Number.isFinite)) throw Error('Nonfinite field on mask ' + off);
  writeFileSync(dir + '/' + off + '.f32', new Uint8Array(values.buffer, 0, solved.size));
  if (split !== 'fit') writeFileSync(dir + '/' + off + '.camera', new Uint8Array(values.buffer, solved.size));
  read.unmap();
  console.log(split, j + 1, masks.length, off, ((performance.now() - start) / 1000).toFixed(1) + 's');
}
writeFileSync(
  dir + '/meta.json',
  JSON.stringify(
    {
      split,
      frozen,
      salt,
      steps,
      masks,
      poseHash,
      meshHash,
      vertices,
      groups: game.groups.length,
      seconds: (performance.now() - start) / 1000,
    },
    null,
    2,
  ),
);
process.exit(0);

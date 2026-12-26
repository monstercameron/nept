// Read the sparse trace before reconstruction. Each texel of the ray map
// corresponds to a different 2x2 screen block, at the active phase.
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { openRange, Shoothouse, assets } from '../range-native.mjs';
import { simulate, splits } from './paths.mjs';

const [tag, size = '640'] = process.argv.slice(2);
const width = Number(size),
  height = (width * 9) / 16;
assert(tag && /^[a-z0-9_-]+$/i.test(tag) && width >= 640 && width % 64 === 0);
const dir = '.research/range-quality/' + tag;
mkdirSync('.research/range-quality', { recursive: true });
mkdirSync(dir);
const plan = {
  width,
  height,
  train: ['door', 'bottles', 'wood', 'lights', 'paper', 'counter'],
  test: splits.dev,
  frames: [5, 10, 15, 20],
};
let targets;
const { renderer } = await openRange(width, height, {
  capture(t) {
    targets = t;
  },
});
const { device } = renderer,
  game = new Shoothouse(assets);
const n = width * height,
  plane = 8 * n;
const read = device.createBuffer({
  size: plane * 4 + plane / 4,
  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
for (const path of [...plan.train, ...plan.test]) {
  game.reset();
  renderer.restart();
  for (let step = 0; step <= 84; step++) {
    const frame = step - 64;
    simulate(game, path, frame, width, height);
    renderer.draw(game.frame, game.transforms);
    if (!plan.frames.includes(frame)) {
      if (step % 6 === 0) await device.queue.onSubmittedWorkDone();
      continue;
    }
    const enc = device.createCommandEncoder();
    for (const [i, k] of [0, 1, 2, 3, 8].entries()) {
      const w = i === 4 ? width / 2 : width;
      enc.copyTextureToBuffer(
        { texture: targets[k] },
        { buffer: read, offset: i * plane, bytesPerRow: w * 8 },
        [w, i === 4 ? height / 2 : height],
      );
    }
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const src = new BigUint64Array(read.getMappedRange()),
      out = new BigUint64Array((n / 4) * 5);
    for (let y = 0; y < height / 2; y++)
      for (let x = 0; x < width / 2; x++) {
        const j = (y * width) / 2 + x;
        const q = (y * 2 + ((step >> 1) & 1)) * width + 2 * x + (step & 1);
        for (let k = 0; k < 4; k++) out[5 * j + k] = src[k * n + q];
        out[5 * j + 4] = src[4 * n + j];
      }
    read.unmap();
    writeFileSync(dir + '/' + path + '-' + frame + '.bin', new Uint8Array(out.buffer));
  }
}
writeFileSync(dir + '/plan.json', JSON.stringify(plan));
device.destroy();
console.log('Captured', plan.frames.length, 'frames per path at', width);
process.exit(0);

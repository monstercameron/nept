// Consecutive final display frames, with and without real scene motion.
import { openRange, Shoothouse, assets } from './range-native.mjs';
import { mkdirSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
const [tag = 'current', source] = process.argv.slice(2);
const width = 960,
  height = 540,
  frames = 48,
  warmup = 80;
const factory = source ? (await import(pathToFileURL(source))).createRangeRenderer : undefined;
const { renderer, output } = await openRange(width, height, {}, factory);
const { device } = renderer,
  game = new Shoothouse(assets);
const bgra = output.format.startsWith('bgra');
const read = device.createBuffer({
  size: width * height * 4,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});
const dir = '.research/range-stability/' + tag;
mkdirSync(dir, { recursive: true });
const result = { width, height, frames, warmup, parity: renderer.parity };
const luma = new Float32Array(width * height);
for (const scene of ['still', 'active', 'pan']) {
  game.reset();
  game.frame.set([width, height], 68);
  let mad = 0,
    large = 0,
    grad = 0,
    energy = 0,
    floor = 0;
  for (let i = 0; i <= frames + warmup; i++) {
    if (scene === 'pan') game.yaw = 0.12 * Math.sin(i / 41);
    game.update(scene === 'still' ? 0 : 1 / 60, width / height);
    renderer.draw(game.frame, game.transforms);
    if (i < warmup) {
      if (i % 6 === 5) await device.queue.onSubmittedWorkDone();
      continue;
    }
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: output }, { buffer: read, bytesPerRow: width * 4 }, [width, height]);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Uint8Array(read.getMappedRange());
    for (let j = 0; j < luma.length; j++) {
      const k = j * 4;
      const y = 0.2126 * data[k + (bgra ? 2 : 0)] + 0.7152 * data[k + 1] + 0.0722 * data[k + (bgra ? 0 : 2)];
      if (i > warmup) {
        const d = Math.abs(y - luma[j]);
        mad += d;
        large += Number(d > 5);
        energy += y;
        if (j >= (luma.length * 2) / 3) floor += d;
        if (j % width) grad += Math.abs(y - luma[j - 1]);
      }
      luma[j] = y;
    }
    read.unmap();
  }
  const n = width * height * frames;
  result[scene] = {
    mean: energy / n,
    meanDelta: mad / n,
    above5Pct: (large * 100) / n,
    bottomDelta: (floor * 3) / n,
    gradient: grad / n,
  };
  console.log(scene, result[scene]);
}
writeFileSync(dir + '/summary.json', JSON.stringify(result, null, 2));
process.exit(0);

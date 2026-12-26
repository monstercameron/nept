// Read the first fixed subpixel of a native frame for material and light
// diagnosis. Copy permissions are local to this process.
import { openRange, Shoothouse, assets } from '../range-native.mjs';
import { mkdirSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { simulate } from './paths.mjs';

const [tag, source = 'src/range/renderer.js', selection = 'still', size = '1280', length = '192'] =
  process.argv.slice(2);
const width = Number(size),
  height = (width * 9) / 16;
if (!tag || width % 64 || width < 64 || Number(length) < 2) throw Error('Invalid G-buffer probe settings');
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
const url = pathToFileURL(source).href + '?inspectSurfaces';
let targets;
const { createRangeRenderer } = await import(url);
const { renderer } = await openRange(
  width,
  height,
  {
    capture: (t) => {
      targets = t;
    },
  },
  createRangeRenderer,
);
const { device } = renderer;
const labels = ['position', 'normal', 'base', 'light', 'rays', 'radiance', 'display'];
const read = device.createBuffer({
  size: width * height * 8,
  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
for (const name of selection.split(',')) {
  const game = new Shoothouse(assets);
  const frame = { scope: 21, magazine: 13, flash: 9 }[name] ?? 0;
  renderer.restart();
  for (let i = frame - Number(length) + 1; i <= frame; i++) {
    simulate(game, name, i, width, height);
    renderer.draw(game.frame, game.transforms);
    if (i % 6 === 0) await device.queue.onSubmittedWorkDone();
  }
  for (const [i, texture] of targets.entries()) {
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture }, { buffer: read, bytesPerRow: width * 8 }, [width, height]);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    writeFileSync(dir + '/' + name + '-' + labels[i] + '.f16', new Uint8Array(read.getMappedRange()));
    read.unmap();
  }
  writeFileSync(
    dir + '/' + name + '.json',
    JSON.stringify({ width, height, labels, frame: Array.from(game.frame) }),
  );
  console.log(name);
}
process.exit(0);

// Inspect the actual WebGPU color attachment. No overlays or browser scaling.
import { openRange, Shoothouse, assets, python } from '../range-native.mjs';
import { mkdirSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { execFileSync } from 'node:child_process';
import { simulate } from './paths.mjs';

const [tag, source, selection = 'still,near', size = '1280', length = '48'] = process.argv.slice(2);
const width = Number(size),
  height = (width * 9) / 16,
  frames = Number(length);
if (width % 64 || width < 64 || !Number.isInteger(frames) || frames < 2) throw Error('Bad dimensions');
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
const rendererFactory = (await import(pathToFileURL(source))).createRangeRenderer;
const options = JSON.parse(process.env.RANGE_OPTIONS ?? '{}');
const { renderer, output } = await openRange(width, height, options, rendererFactory);
const { device } = renderer,
  game = new Shoothouse(assets);
const read = device.createBuffer({
  size: width * height * 4,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});
for (const name of selection.split(',')) {
  game.reset();
  const frame = { still: 0, near: 0, flash: 9, scope: 21, magazine: 13, lamp: 15, lamps: 5 }[name] ?? 18;
  for (let i = frame - frames + 1; i <= frame; i++) {
    simulate(game, name, i, width, height);
    renderer.draw(game.frame, game.transforms);
    if (i % 6 === 0) await device.queue.onSubmittedWorkDone();
  }
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: output }, { buffer: read, bytesPerRow: width * 4 }, [width, height]);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const image = execFileSync(
    python,
    [
      '-c',
      `import sys
from PIL import Image
im=Image.frombytes('RGBA',(${width},${height}),sys.stdin.buffer.read(),'raw','${output.format.startsWith('bgra') ? 'BGRA' : 'RGBA'}')
im.convert('RGB').save(sys.stdout.buffer,'PNG')`,
    ],
    { input: new Uint8Array(read.getMappedRange()), maxBuffer: width * height * 4 },
  );
  read.unmap();
  writeFileSync(dir + '/' + name + '.png', image);
  console.log(tag, name);
}
process.exit(0);

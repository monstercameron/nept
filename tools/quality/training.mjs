import { openRange, Shoothouse, assets } from '../range-native.mjs';
import {
  mkdirSync,
  readFileSync,
  writeFileSync,
  existsSync,
  renameSync,
  statSync,
  openSync,
  closeSync,
  writeSync,
} from 'node:fs';
import { pathToFileURL } from 'node:url';
import { simulate, splits } from './paths.mjs';

const [tag = 'inputs', selection = 'train', size = '768', length = '48', source] = process.argv.slice(2);
const width = Number(size),
  height = (width * 9) / 16,
  frames = Number(length),
  warmup = 48;
const bytes = width * height * 12;
if (width % 64 || width < 64 || !Number.isInteger(frames) || frames <= 0)
  throw Error('Invalid capture dimensions');
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
const clips = splits[selection] ?? selection.split(',');
const directional = process.env.DIRECTIONAL_INPUTS === '1';
const factory = source ? (await import(pathToFileURL(source))).createRangeRenderer : undefined;
let buffer;
function displayProbe(device) {
  buffer = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  return { buffer, code: readFileSync('tools/quality/display-probe.wgsl', 'utf8') };
}
const options = { displayProbe };
if (directional) {
  options.transformShader = (code) => {
    const signed = code.replace(
      'disagreement=abs(lum(sum-sampleColor))',
      'disagreement=lum(sum-sampleColor)',
    );
    if (!signed.includes('disagreement=lum(sum-sampleColor)')) throw Error('Missing signed sample feature');
    return signed
      .replace('pack4x8unorm(data)', 'pack4x8unorm(vec4f(data.rgb,(128.+127.*data.a)/255.))')
      .replace('!shadowChanged(p.xyz)', '!displayChanged(p.xyz,q)');
  };
}
if (process.env.REFLECTION_NET)
  options.models = { ...assets.models, room: JSON.parse(readFileSync(process.env.REFLECTION_NET, 'utf8')) };
const { renderer } = await openRange(width, height, options, factory);
if (!buffer) throw Error('Renderer does not support display capture');
const { device } = renderer,
  game = new Shoothouse(assets);
const read = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const metadata = JSON.stringify({
  width,
  height,
  frames,
  warmup,
  recordBytes: 12,
  ...(directional ? { signed: true } : {}),
});
const path = dir + '/capture.json';
if (existsSync(path) && readFileSync(path, 'utf8') !== metadata) throw Error('Incompatible capture ' + path);
writeFileSync(path, metadata);
for (const name of clips) {
  const file = dir + '/' + name + '.bin';
  if (process.env.SKIP_EXISTING === '1' && existsSync(file) && statSync(file).size === bytes * frames)
    continue;
  const fd = openSync(file + '.part', 'w');
  const t = performance.now();
  game.reset();
  try {
    for (let i = -warmup; i < frames; i++) {
      simulate(game, name, i, width, height);
      renderer.draw(game.frame, game.transforms);
      if (i < 0) {
        if (i % 6 === 0) await device.queue.onSubmittedWorkDone();
        continue;
      }
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(buffer, 0, read, 0, bytes);
      device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const data = new Uint8Array(read.getMappedRange());
      if (!i && !data.some((x) => x > 0)) throw Error('Empty capture for ' + name);
      let n = 0;
      while (n < bytes) n += writeSync(fd, data, n, bytes - n);
      read.unmap();
    }
  } finally {
    closeSync(fd);
  }
  renameSync(file + '.part', file);
  console.log(name, ((performance.now() - t) / 1000).toFixed(2) + 's');
}
process.exit(0);

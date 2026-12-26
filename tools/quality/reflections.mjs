import { openRange, Shoothouse, assets } from '../range-native.mjs';
import {
  mkdirSync,
  readFileSync,
  writeFileSync,
  existsSync,
  renameSync,
  openSync,
  closeSync,
  writeSync,
} from 'node:fs';
import { pathToFileURL } from 'node:url';
import { simulate, splits } from './paths.mjs';

const [
  tag,
  selection = 'train',
  size = '768',
  length = '48',
  rayCount = '128',
  source = 'src/range/renderer.js',
] = process.argv.slice(2);
const width = Number(size),
  height = (width * 9) / 16,
  frames = Number(length),
  rays = Number(rayCount),
  warmup = 48;
if (
  width % 64 ||
  !Number.isInteger(frames) ||
  frames < 1 ||
  !Number.isInteger(rays) ||
  rays < 1 ||
  rays > 512
)
  throw Error('Invalid reflection capture dimensions');
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
const clips = splits[selection] ?? selection.split(',');
const bytes = width * height * 48;
let probe;
function shadowProbe(device) {
  const buffer = device.createBuffer({
    size: bytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  probe = {
    code: readFileSync('tools/quality/reflection-probe.wgsl', 'utf8'),
    buffer,
    bindings: [0, 1, 3, 6, 7, 8, 9, 13, 14, 15, 16, 20, 21, 22, 23, 24, 26, 35],
    samples: 0,
  };
  return probe;
}
function transformShader(code) {
  const insert = 'let weights=roomNet(a,b,c);';
  if (!code.includes(insert)) throw Error('No matching reflection pass');
  // The ordinary "fresh" and "local" samples coincide for this sparse
  // lattice. Also record an inverse-luminance average as a new alternative.
  // Leave the existing model's recurrence untouched while gathering labels.
  if (!code.includes('let robust=')) {
    code = code
      .replace('var moment=0.;', 'var moment=0.;var balanced=vec4f(0);')
      .replace(
        'wideSum+=w*item.rgb;',
        'balanced+=vec4f(item.rgb,1.)*(w/(.12+lum(item.rgb)));wideSum+=w*item.rgb;',
      )
      .replace('let wide=wideSum/mass;', 'let robust=balanced.rgb/balanced.a;let wide=wideSum/mass;');
  }
  // The deployed model may omit the robust sample. The data capture
  // still needs that candidate, independent of the active network features.
  code = code.replace('if robustSample {balanced+=', 'if true {balanced+=');
  return code.replace(
    insert,
    `recordReflection(q,p.xyz,n,cell,valid,robust,local,wide,prev,raw.a,mass,sd,motion,nearMass);
  ${insert}`,
  );
}
const { createRangeRenderer } = await import(pathToFileURL(source));
const { renderer } = await openRange(width, height, { shadowProbe, transformShader }, createRangeRenderer);
const { device } = renderer,
  game = new Shoothouse(assets);
const read = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const meta = JSON.stringify({ width, height, frames, warmup, recordBytes: 48, rays });
if (existsSync(dir + '/capture.json') && readFileSync(dir + '/capture.json', 'utf8') !== meta)
  throw Error('Incompatible capture');
writeFileSync(dir + '/capture.json', meta);
for (const clip of clips) {
  const file = dir + '/' + clip + '.bin';
  if (process.env.SKIP_EXISTING === '1' && existsSync(file) && existsSync(file + '.json')) continue;
  const start = performance.now();
  const fd = openSync(file + '.part', 'w');
  const counts = [];
  game.reset();
  try {
    for (let i = -warmup; i < frames; i++) {
      simulate(game, clip, i, width, height);
      probe.samples = i < 0 ? 0 : rays;
      if (i >= 0) {
        const clear = device.createCommandEncoder();
        clear.clearBuffer(probe.buffer);
        device.queue.submit([clear.finish()]);
      }
      renderer.draw(game.frame, game.transforms);
      if (i < 0) {
        if (i % 6 === 0) await device.queue.onSubmittedWorkDone();
        continue;
      }
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(probe.buffer, 0, read, 0, bytes);
      device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const a = new Uint32Array(read.getMappedRange());
      let end = 0;
      for (let k = 0; k < a.length; k += 12) {
        if (a[k + 10] === 0) continue;
        if (end !== k) for (let j = 0; j < 12; j++) a[end + j] = a[k + j];
        end += 12;
      }
      if (!end) throw Error('No reflection candidates for ' + clip);
      const chunk = new Uint8Array(a.buffer, 0, end * 4);
      let cursor = 0;
      while (cursor < chunk.length) cursor += writeSync(fd, chunk, cursor, chunk.length - cursor);
      counts.push(end / 12);
      read.unmap();
    }
  } finally {
    closeSync(fd);
  }
  renameSync(file + '.part', file);
  writeFileSync(file + '.json', JSON.stringify(counts));
  console.log(
    tag,
    clip,
    counts.reduce((a, b) => a + b),
    'pixels',
    ((performance.now() - start) / 1000).toFixed(2) + 's',
  );
}
process.exit(0);

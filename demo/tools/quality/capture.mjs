import { openRange, Shoothouse, assets } from '../range-native.mjs';
import { mkdirSync, readFileSync, writeFileSync, existsSync, renameSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { transportReplay, fieldLoader } from './transport-replay.mjs';
import { InteractiveRange } from '../../src/range/gameplay.js';
import { fingerprint, requireMatchingField, transportSettings } from './transport-settings.mjs';
import { simulate, splits } from './paths.mjs';

const [tag = 'candidate', selection = 'dev', size = '768', length = '32', factor = '1', rays = '0', source] =
  process.argv.slice(2);
const fieldTest = process.env.TRANSPORT_CLIPS === '1';
const staticTest = process.env.STATIC_CLIPS === '1';
if (staticTest && fieldTest) throw Error('Choose static or animated transport replay');
const field = (fieldTest || staticTest) && Number(rays) ? {} : null;
const width = Number(size),
  height = (width * 9) / 16,
  scale = Number(factor),
  grid = Number(rays);
const w = width * scale,
  h = height * scale,
  frames = Number(length),
  warmup = fieldTest ? 129 : staticTest ? 0 : 48;
if (
  width % 64 ||
  !Number.isInteger(grid) ||
  grid < 0 ||
  grid > 16 ||
  !Number.isInteger(scale) ||
  scale < 1 ||
  scale > 4 ||
  !Number.isInteger(frames) ||
  frames <= 0
)
  throw Error('Invalid capture dimensions');
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
const paths = splits[selection] ?? selection.split(',');
if (fieldTest && frames !== 25 && frames !== 96) throw Error('Use 25 snapshots or 96 consecutive frames');
const factory = field
  ? await transportReplay(source ?? 'src/range/renderer.js')
  : source
    ? (await import(pathToFileURL(source))).createRangeRenderer
    : undefined;
const referenceShader = grid
  ? readFileSync(process.env.REFERENCE_SHADER ?? 'tools/quality/reference.wgsl', 'utf8')
  : null;
const resolveModel = process.env.RESOLVE_NET
  ? JSON.parse(readFileSync(process.env.RESOLVE_NET, 'utf8'))
  : null;
const resolveShader = resolveModel
  ? readFileSync(
      resolveModel.directional ? 'tools/quality/directional.wgsl' : 'tools/quality/resolve.wgsl',
      'utf8',
    )
  : null;
const models = process.env.REFLECTION_NET
  ? { ...assets.models, room: JSON.parse(readFileSync(process.env.REFLECTION_NET, 'utf8')) }
  : assets.models;
const setting = transportSettings();
const articulated = setting.scene === 'range';
const overrides = { referenceShader, resolveModel, resolveShader, models, field, articulated };
if (fieldTest || staticTest)
  overrides.observe = (_, mesh) => {
    setting.meshHash = fingerprint(mesh);
  };
if (resolveModel?.directional) {
  overrides.transformShader = (code) => {
    const result = code.replace(
      'disagreement=abs(lum(sum-sampleColor))',
      'disagreement=lum(sum-sampleColor)',
    );
    if (!result.includes('disagreement=lum(sum-sampleColor)')) throw Error('Missing signed sample feature');
    return result.includes('fn displayChanged(')
      ? result.replace('!shadowChanged(p.xyz)', '!displayChanged(p.xyz,q)')
      : result;
  };
}
const { renderer, output } = await openRange(w, h, overrides, factory);
if (resolveModel && renderer.parity.resolve === undefined) throw Error('Display network was not loaded');
const { device } = renderer,
  game = articulated ? new InteractiveRange(assets) : new Shoothouse(assets);
function pose(name, i) {
  simulate(game, name, i, w, h);
  game.frame[75] = setting.off;
}
const bgra = output.format.startsWith('bgra');
const read = device.createBuffer({
  size: w * h * 4,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});
const info = { width, height, scale, grid, frames, warmup, ...setting };
if (fieldTest)
  info.samples = Array.from({ length: frames }, (_, i) => Math.min(96, 1 + (frames === 25 ? 4 : 1) * i));
if (staticTest) {
  info.samples = field ? [1] : [1, 4, 16, 32, 48, 64, 96, 128, 180, 240, 360, 480, 600, 660, 720, 780];
  if (frames !== info.samples.length) throw Error('Use 16 snapshots or one dense target');
}
const meta = dir + '/capture.json';
if (existsSync(meta) && JSON.stringify(JSON.parse(readFileSync(meta))) !== JSON.stringify(info))
  throw Error('Incompatible capture in ' + dir);
writeFileSync(meta, JSON.stringify(info));
async function copy(rgb, k) {
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: output }, { buffer: read, bytesPerRow: w * 4 }, [w, h]);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const bytes = new Uint8Array(read.getMappedRange());
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      let r = 0,
        g = 0,
        b = 0;
      for (let v = 0; v < scale; v++)
        for (let u = 0; u < scale; u++) {
          const offset = ((scale * y + v) * w + scale * x + u) * 4;
          r += bytes[offset];
          g += bytes[offset + 1];
          b += bytes[offset + 2];
        }
      const area = scale * scale;
      rgb[k++] = Math.round((bgra ? b : r) / area);
      rgb[k++] = Math.round(g / area);
      rgb[k++] = Math.round((bgra ? r : b) / area);
    }
  read.unmap();
}
for (const name of paths) {
  const path = dir + '/' + name + '.rgb';
  if (process.env.SKIP_EXISTING === '1' && existsSync(path)) continue;
  game.reset();
  const data = Buffer.alloc(width * height * 3 * frames);
  const t = performance.now();
  if (fieldTest || staticTest) renderer.restart();
  const readField = field && !staticTest ? fieldLoader(name, setting) : null;
  if (staticTest) {
    for (let j = -24; j <= 0; j++) pose(name, j);
    if (field) {
      const folder = '.research/range-quality/irr-' + name + '-stationary/';
      const config = JSON.parse(readFileSync(folder + 'transport.json'));
      requireMatchingField(config, setting, name, 'dense');
      field.bytes = readFileSync(folder + config.saved.at(-1) + '.f32');
      renderer.draw(game.frame, game.transforms, 0);
    }
  }
  for (let i = -warmup; i < (fieldTest ? 96 : staticTest ? info.samples.at(-1) : frames); i++) {
    if (!staticTest) pose(name, fieldTest ? i + 1 : i);
    const snapshot = fieldTest || staticTest ? info.samples.indexOf(i + 1) : i;
    if (field && !staticTest) {
      // Prime the frame counter once so reflected paths can query irradiance.
      if (snapshot < 0 && i !== -1) continue;
      field.bytes = readField(Math.max(i + 1, 1));
    }
    renderer.draw(game.frame, game.transforms, snapshot < 0 ? 0 : grid);
    if (snapshot >= 0) await copy(data, snapshot * width * height * 3);
    else if (i % 6 === 0) await device.queue.onSubmittedWorkDone();
  }
  if (!data.some((x) => x > 32)) throw Error('Empty output for ' + name);
  writeFileSync(path + '.tmp', data);
  renameSync(path + '.tmp', path);
  console.log(tag, name, ((performance.now() - t) / 1000).toFixed(2) + 's');
}
process.exit(0);

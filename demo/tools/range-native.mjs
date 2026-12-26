import { fixedRules } from './quality/fixed-rules.mjs';
import { registerHooks } from 'node:module';
import { readFileSync, existsSync } from 'node:fs';
import { create, globals } from 'webgpu';
export { Shoothouse } from '../src/range/simulation.js';
import { execFileSync } from 'node:child_process';
registerHooks({
  load(url, ctx, next) {
    if (!url.endsWith('.wgsl?raw')) return next(url, ctx);
    return {
      format: 'module',
      shortCircuit: true,
      source: 'export default ' + JSON.stringify(readFileSync(new URL(url), 'utf8')),
    };
  },
});
const { createRangeRenderer } = await import('../src/range/renderer.js');
Object.assign(globalThis, globals);
const gpu = create([]);
Object.defineProperty(navigator, 'gpu', { value: gpu });
const file = (n) => readFileSync('public/range/' + n);
const interpreter = [
  '.venv/Scripts/python.exe',
  '.venv/bin/python',
  '../.venv/Scripts/python.exe',
  '../.venv/bin/python',
  '../research/.venv/Scripts/python.exe',
  '../research/.venv/bin/python',
  '../../NePT/.venv/Scripts/python.exe',
].find((p) => existsSync(p));
export const python = process.env.PYTHON || interpreter || 'python';
const images = ['color', 'orm', 'normal', 'panels'].map((k) => {
  const atlas = process.env['RANGE_' + k.toUpperCase()] ?? process.env.RANGE_ATLAS;
  const dir = atlas && k !== 'panels' ? '.research/range-quality/atlas-' + atlas : 'public/range';
  const bytes = execFileSync(
    python,
    [
      '-c',
      `
import sys,struct
from PIL import Image
im=Image.open(sys.argv[1]).convert('RGBA')
sys.stdout.buffer.write(struct.pack('<2I',*im.size))
sys.stdout.buffer.write(im.tobytes())`,
      dir + '/' + k + '.jpg',
    ],
    { maxBuffer: 8192 * 8192 * 4 + 8 },
  );
  return { width: bytes.readUInt32LE(0), height: bytes.readUInt32LE(4), data: bytes.subarray(8) };
});
export const assets = {
  nedo: process.env.RANGE_CLOTH === '1' ? file('nedo/nedo-2026-12-08.bin').buffer : null,
  data: JSON.parse(file('scene.json')),
  mesh: file('mesh.bin').buffer,
  poses: file('poses.bin').buffer,
  images,
  models: JSON.parse(readFileSync('public/models/networks.json')),
};

export async function openRange(width, height, options = {}, factory = createRangeRenderer) {
  let output;
  const canvas = {
    getContext() {
      return {
        configure({ device, format }) {
          output = device.createTexture({
            size: [width, height],
            format,
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
          });
        },
        getCurrentTexture() {
          return output;
        },
      };
    },
  };
  // Explicit checkpoints and ablation switches take priority over the
  // range defaults. Keep the shared model bundle unchanged for other scenes.
  const room = options.models?.room;
  const renderer = await factory(
    canvas,
    {
      ...assets,
      reflectionModel: room !== assets.models.room ? room : undefined,
      controls: fixedRules(process.env.NEPT_CONTROL),
      legacyReflections: process.env.LEGACY_REFLECTIONS === '1',
      disableResolve: process.env.DISABLE_RESOLVE === '1',
      ...options,
    },
    (e) => {
      throw Error(e);
    },
  );
  renderer.resize(width, height);
  return { renderer, output };
}

// Compare exactly the same view and light state with and without material
// color in diffuse secondary hits, and with diffuse interreflection disabled.
import { mkdirSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { InteractiveRange } from '../../src/range/gameplay.js';
process.env.RANGE_CLOTH = '1';
const { openRange, assets, python } = await import('../range-native.mjs');

const views = {
  rear: [0, 0.4, 1.04, 3.141592653589793, 0.18],
  booth: [-1.14, 0.35, 2.55, -0.55, 0.28],
  table: [1.48, 0.36, 3.88, 0.71, 0.52],
  center: [0, 0.38, 1.6, 0, 0.085],
  lane: [-0.4, 0.4, 6.7, 0.25, 0.24],
  storage: [1, 0.4, 9, 0.73, 0.18],
  far: [-3.35, 0.4, 16.4, -0.1, 0.18],
  final: [0.1, 0.35, 21.4, 0.35, 0.095],
  dark: [0, 0.4, 1.04, 3.141592653589793, 0.18, 4095],
  torch: [0, 0.4, 1.04, 3.141592653589793, 0.18, 4095, 1],
  night: [1, 0.4, 9, 0.73, 0.18, 4095],
  under: [0.08, 0.1, 5.75, 0, 0.34, 4095, 1],
};
const [tag = 'gi', selection = 'all', w = '896', length = '112', source = 'src/range/renderer.js'] =
  process.argv.slice(2);
const width = Number(w),
  height = (width * 9) / 16,
  frames = Number(length);
if (!/^[a-z0-9_-]+$/i.test(tag) || width % 64 || width < 64 || !Number.isInteger(frames) || frames < 4)
  throw Error('Bad capture arguments');
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
let captures;
const factory = (await import(pathToFileURL(source))).createRangeRenderer;
const { renderer, output } = await openRange(
  width,
  height,
  {
    articulated: true,
    ...JSON.parse(process.env.RANGE_OPTIONS ?? '{}'),
    capture(textures) {
      captures = textures;
    },
  },
  factory,
);
const { device } = renderer;
const game = new InteractiveRange(assets);
const pixels = width * height;
const read = device.createBuffer({
  size: pixels * 36,
  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
const names = selection === 'all' ? Object.keys(views) : selection.split(',');
const modes = ['full', 'neutral', 'direct'];
const params = {
  views: Object.fromEntries(names.map((n) => [n, views[n]])),
  width,
  height,
  frames,
  modes,
  format: output.format,
};
writeFileSync(dir + '/capture.json', JSON.stringify(params, null, 2));
for (const name of names) {
  const [x, y, z, yaw, pitch, mask = 0, beam = 0] = views[name];
  for (const mode of modes) {
    renderer.setBounceMode(mode);
    renderer.restart();
    game.reset();
    game.clock = 2;
    game.drawWeapon = false;
    game.eye.set(x, y, z);
    game.pitch = pitch;
    game.yaw = yaw;
    game.update(0, 16 / 9, false);
    game.frame.set([width, height], 68);
    game.frame[75] = mask;
    game.frame[76] = beam;
    game.frame[71] = 1;
    for (let i = 0; i < frames; i++) {
      renderer.draw(game.frame, game.transforms, 0, game);
      if (i % 8 === 7) await device.queue.onSubmittedWorkDone();
    }
    // Read only the first coverage plane for the position, normal, incident
    // illumination before the display transform and the linear composite.
    const enc = device.createCommandEncoder();
    let offset = 0;
    for (const texture of [captures[0], captures[1], captures[3], captures[5], output]) {
      const bytesPerRow = width * (texture === output ? 4 : 8);
      enc.copyTextureToBuffer({ texture }, { buffer: read, bytesPerRow, offset }, [width, height]);
      offset += bytesPerRow * height;
    }
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    writeFileSync(dir + '/' + name + '-' + mode + '.raw', new Uint8Array(read.getMappedRange()));
    read.unmap();
  }
  console.log(name);
  execFileSync(python, ['tools/quality/radiosity.py', dir, name], { stdio: 'inherit' });
}
process.exit(0);

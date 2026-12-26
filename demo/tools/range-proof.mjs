import { pathToFileURL } from 'node:url';
import { writeFileSync, mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { Shoothouse, assets, python, openRange } from './range-native.mjs';
import { InteractiveRange } from '../src/range/gameplay.js';

mkdirSync('.research', { recursive: true });
const actions = process.argv.slice(2);
// The playable range adds articulated bodies and needs larger GPU buffers.
const articulated = actions.includes('smoke');
if (articulated && actions.length !== 1) throw Error('Run the interactive smoke pose separately');
const game = articulated ? new InteractiveRange(assets) : new Shoothouse(assets);
const width = 1280,
  height = 720;
const factory = process.env.RANGE_RENDERER
  ? (await import(pathToFileURL(process.env.RANGE_RENDERER))).createRangeRenderer
  : undefined;
const { renderer, output } = await openRange(width, height, { articulated }, factory);
const { device } = renderer;
const read = device.createBuffer({
  size: width * height * 4,
  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
let bench;
for (const action of actions) {
  if (
    !['aim', 'walk', 'bench', 'cleared', 'shot', 'smoke', 'reload', 'still', 'idle', 'home'].includes(action)
  )
    throw Error('Unknown pose ' + action);
  game.reset();
  if (action === 'aim') game.zoom = 1;
  if (action === 'walk') {
    game.eye.set(1, 0.4, 7.1);
    game.yaw = -0.45;
  }
  if (action === 'bench' || action === 'cleared') {
    game.eye.set(1.7, 0.278, 3.83);
    game.pitch = 0.52;
    if (action === 'cleared') {
      const bottle = game.groups[11];
      bottle.broken = true;
      bottle.hit = game.clock;
    }
  }
  if (action === 'shot') game.shoot();
  if (articulated) {
    // Finish drawing the weapon before spawning smoke at the barrel tip.
    for (let i = 0; i < 60; i++) game.update(1 / 30, width / height);
    game.shoot();
    if (!game.fx.some((bit) => bit.kind === 39)) throw Error('Shot produced no muzzle smoke');
  }
  if (action === 'reload') {
    game.ammo = 5;
    game.reload();
  }
  game.update(
    articulated ? 0.14 : action === 'shot' ? 0.025 : action === 'reload' ? 0.84 : 0.01,
    width / height,
    action === 'aim',
  );
  game.frame.set([width, height], 68);
  async function render(effects) {
    for (let i = 0; i < (action === 'cleared' ? 8 : 24); i++) {
      renderer.draw(game.frame, game.transforms, 0, effects);
      if (i % 4 === 3) await device.queue.onSubmittedWorkDone();
    }
  }
  async function sample(name) {
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: output }, { buffer: read, bytesPerRow: width * 4 }, [width, height]);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const path = '.research/range-' + name;
    writeFileSync(path + '.raw', new Uint8Array(read.getMappedRange()));
    read.unmap();
    // Probe the cast shadow on bare wood, outside the green bottle silhouette,
    // and a control region on the same plank, in 1280x720 display coordinates.
    const probes = JSON.parse(
      execFileSync(
        python,
        [
          '-c',
          `
from PIL import Image, ImageStat
im=Image.frombytes('RGBA',(1280,720),open('${path}.raw','rb').read(),'raw','${output.format.startsWith('bgra') ? 'BGRA' : 'RGBA'}')
im.save('${path}.png')
print([ImageStat.Stat(im.crop(box).convert('L')).mean[0] for box in [(370,416,408,427),(292,416,330,427)]])
`,
        ],
        { encoding: 'utf8' },
      ),
    );
    console.log(path + '.png');
    return probes;
  }
  if (articulated) {
    const fx = game.fx.filter((bit) => bit.kind !== 39);
    if (fx.length === game.fx.length) throw Error('No live smoke at capture time');
    await render({ ...game, fx });
    await sample('without-smoke');
    renderer.restart();
  }
  await render(articulated ? game : undefined);
  const probes = await sample(action);
  if (action === 'cleared' && bench) {
    // Compare the eight-frame response with the settled change at the
    // same exposure. This remains meaningful as fixture powers change.
    for (let i = 8; i < 192; i++) {
      renderer.draw(game.frame, game.transforms);
      if (i % 8 === 7) await device.queue.onSubmittedWorkDone();
    }
    const settled = await sample('settled');
    const signal = settled[0] - bench[0];
    const residual = Math.abs(probes[0] - settled[0]);
    const drift = Math.max(Math.abs(probes[1] - bench[1]), Math.abs(settled[1] - bench[1]));
    console.log({ bench, probes, settled, signal, residual, drift });
    if (signal < 15 || residual > signal * 0.1 || drift > signal * 0.15)
      throw Error(
        'Expected a clear cast shadow, at least 90% recovery at frame eight, and stable control wood',
      );
  }
  bench = action === 'bench' ? probes : null;
}
process.exit(0);

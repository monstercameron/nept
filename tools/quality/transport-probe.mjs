// Read the transport field without dispatching any screen passes.
import { openRange, Shoothouse, assets } from '../range-native.mjs';
import { mkdirSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { simulate } from './paths.mjs';

const [tag, source = 'src/range/renderer.js', mode = 'candidate', limit = '600', path = 'still', salt = '0'] =
  process.argv.slice(2);
const dense = mode.startsWith('dense');
const animated = mode.endsWith('motion');
const stride = Number(process.env.TRANSPORT_STRIDE ?? 4);
const repeats = animated && dense ? Number(process.env.TRANSPORT_REPEATS ?? 192) : 1;
if (
  !Number.isInteger(stride) ||
  stride < 1 ||
  !Number.isInteger(repeats) ||
  (animated && dense && repeats <= 24)
)
  throw Error('Invalid sample stride or dense solve length');
if (
  !['candidate', 'dense', 'motion', 'dense-motion'].includes(mode) ||
  !Number.isInteger(+limit) ||
  +limit < 1
)
  throw Error('Invalid measurement');
const dir = '.research/range-quality/' + tag;
mkdirSync(dir, { recursive: true });
const url = pathToFileURL(source).href + '?lightingProbe';
function sub(s, a, b) {
  if (!s.includes(a)) throw Error('Missing probe insertion point ' + a);
  return s.replace(a, b);
}
const { createRangeRenderer } = await import(url);
const width = 128,
  height = 72;
let solved, vertices;
const options = {
  dense,
  transportOnly: true,
  observe(buffer, mesh, count) {
    solved = buffer;
    vertices = count;
    const attribs = new Float32Array(mesh, 0, count * 12);
    const ids = new Uint32Array(count);
    for (let i = 0; i < count; i++) ids[i] = attribs[i * 12 + 3];
    writeFileSync(dir + '/group.u32', new Uint8Array(ids.buffer));
  },
};
if (dense)
  options.transformShader = (code) => {
    // Independent MC stream for every vertex. Use a common visit schedule and
    // a short burn-in before averaging observations of the recurrent solution.
    let s = sub(code, 'let compact=step>=4u', 'let compact=false && step>=4u');
    s = sub(s, 'let keep=step>=4u', 'let keep=false && step>=4u');
    const start = s.indexOf('let seed=', s.indexOf('fn gather('));
    const end = s.indexOf(s.includes('let horizon=') ? 'let horizon=' : 'let sampleLight=', start);
    if (start < 0 || end < start) throw Error('Check gather shader layout');
    const separate = s.includes('sampled:ptr<function,vec3f>');
    const shift = separate ? ',0.,&sampled' : s.includes('receiver:bool,shift:f32') ? ',0.' : '';
    const sample = `let seed=(step+1u)*31337u+i*71u+${Number(salt) >>> 0}u;
  var sum=vec3f(0);
  for(var j=0u;j<2u;j++){
    let a=(f32(j)+random01(seed+j))*.5;
    let phi=6.2831853*random01(seed+4u+j);
    let dir=n*sqrt(1.-a)+sqrt(a)*(cos(phi)*u+sin(phi)*b);
    sum+=min(vec3f(2.),estimateHit(rangeHit(origin,dir,20.,false),true));
  }
  let first=step==0u||old.powers==0u;
  let count=max(1.,f32(step)-23.);
  let alpha=select(1./count,1.,first);
  var sampled=vec3f(0);
  let stochastic=alpha;
  let light=illuminate(origin,n,seed,id!=0u && n.y>.18 && p.y<2.${shift});
  `;
    s = s.slice(0, start) + sample + s.slice(end);
    if (separate) {
      // Average the entire fixture in the dense solve with a single
      // independently rotated sample per visit, independent of runtime taps.
      s = s.replace(
        /  if !receiver \{\n    let offset=\(strip.z-source.z\)[\s\S]*?\n  \}/,
        '  if !receiver {y=white*lightSample(p,n,strip-p)*stripPower' +
          (s.includes('fn tubeFalloff') ? '*tubeFalloff(d)' : '') +
          ';}',
      );
    }
    return s;
  };
const { renderer } = await openRange(width, height, options, createRangeRenderer);
const { device } = renderer;
const read = device.createBuffer({
  size: solved.size,
  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
const game = new Shoothouse(assets);
for (let i = animated ? -128 : -24; i <= 0; i++) {
  simulate(game, path, i, width, height);
  if (animated && !dense) {
    renderer.draw(game.frame, game.transforms);
    if (i % 8 === 0) await device.queue.onSubmittedWorkDone();
  }
}
const start = performance.now(),
  saved = [];
for (let i = 1; i <= Number(limit); i++) {
  const sample = animated
    ? (i - 1) % stride === 0 || i == +limit
    : [
        1,
        2,
        4,
        8,
        16,
        24,
        32,
        48,
        64,
        96,
        128,
        180,
        240,
        360,
        480,
        600,
        900,
        1200,
        1800,
        3600,
        +limit,
      ].includes(i);
  if (animated) {
    simulate(game, path, i, width, height);
    if (dense) {
      if (!sample) continue;
      if (game.frame[70] || game.frame[79]) throw Error('Avoid impulses in motion reference');
      renderer.restart();
    }
  }
  for (let j = 0; j < repeats; j++) {
    renderer.draw(game.frame, game.transforms);
    if ((j + 1) % 8 === 0) await device.queue.onSubmittedWorkDone();
  }
  if (!sample) {
    if (i % 8 === 0) await device.queue.onSubmittedWorkDone();
    continue;
  }
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(solved, 0, read, 0, solved.size);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  writeFileSync(dir + '/' + i + '.f32', new Uint8Array(read.getMappedRange()));
  read.unmap();
  saved.push(i);
  console.log(tag, i, ((performance.now() - start) / 1000).toFixed(2));
}
writeFileSync(
  dir + '/transport.json',
  JSON.stringify({ tag, source, mode, path, saved, salt, vertices, repeats, stride }, null, 2),
);
process.exit(0);

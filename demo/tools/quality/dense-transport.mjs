import { readFileSync } from 'node:fs';

const reference = readFileSync(new URL('./dense-transport.wgsl', import.meta.url), 'utf8');

// Only the offline probe sees this code. Keep all bindings, the full BVH,
// material lookup, light definitions, skinning and final filter unchanged.
export function denseTransport(code, salt, field = 'camera', primary = 'live', frozen = false) {
  if (!['camera', 'outgoing', 'indirect'].includes(field)) throw Error('Unknown transport field');
  if (!['live', 'fixed', 'fixed-material', 'linear'].includes(primary))
    throw Error('Unknown primary selection');
  if (!Number.isInteger(salt) || salt < 0 || salt > 0xffffffff) throw Error('Expected a u32 salt');
  if (frozen && primary !== 'live') throw Error('Fixture cache requires the live lighting model');
  function locate(anchor, from = 0) {
    const index = code.indexOf(anchor, from);
    if (index < 0 || code.indexOf(anchor, index + 1) !== -1)
      throw Error('Unexpected transport shader layout at ' + anchor);
    return index;
  }
  // Read back the unfiltered irradiance seen by secondary rays or its
  // indirect component. Only bounce is changed. The solver reads historyOut.
  if (field !== 'camera') {
    const output = 'bounce[i]=vec4f(max(y,vec3f(0)),state);';
    locate(output);
    const signal =
      field === 'outgoing'
        ? 'obs.direct.rgb+practicalTint*unpack2x16float(obs.powers).y+diffuse.rgb'
        : 'diffuse.rgb';
    code = code.replace(output, 'bounce[i]=vec4f(' + signal + ',state);');
  }
  if (primary !== 'live') {
    // Keep the originally nearest strip on the primary estimator, even if
    // it has no power. Every other strip retains its secondary estimator.
    const nearest = 'if (off&circuit(p))==0u||off==4095u {return nearest;}';
    const direct = 'let direct=white*min(';
    const sampled = '*sampled=select(y,vec3f(0),receiver);';
    for (const line of [nearest, direct, sampled]) locate(line);
    code = code
      .replace(nearest, 'if off<=4095u {return nearest;}')
      .replace(direct, 'var direct=white*min(')
      .replace(sampled, 'if !liveStrip(source) {y=vec3f(0);direct=vec3f(0);}\n  ' + sampled);
  }
  if (primary === 'fixed-material' || primary === 'linear') {
    // Treat a dark tube as the same non-reflecting material as a lit tube.
    const material = 'if abs(abs(p.x)-3.1)>.24 || !liveStrip(p)';
    locate(material);
    code = code.replace(material, 'if abs(abs(p.x)-3.1)>.24');
  }
  if (primary === 'linear') {
    // The unclipped run is a numerical check on superposition.
    const endpoint = 'min(unpack4x8unorm(l.y).rgb*y,vec3f(2.))';
    const direct = 'return vec4f(min(y,vec3f(12)),select(';
    for (const line of [endpoint, direct]) locate(line);
    code = code.replace(endpoint, 'unpack4x8unorm(l.y).rgb*y').replace(direct, 'return vec4f(y,select(');
  }
  // A frozen capture restarts on every pose and mask. Reuse deterministic
  // contributions in the otherwise unused slope field. Only the primary
  // strip sample and the six diffuse directions change between visits.
  if (frozen) {
    const store = '*sampled=select(y,vec3f(0),receiver);';
    const extra = 'y+=stripSpectrum(p,center)*stripPower';
    const cap = 'return vec4f(min(y,vec3f(12)),select(';
    for (const line of [store, extra, cap]) locate(line);
    code = code
      .replace(store, 'if f.gi.x==0u {')
      .replace(extra, '*sampled=(*sampled)+stripSpectrum(p,center)*stripPower')
      .replace(cap, '}\n  return vec4f(min(y+(*sampled),vec3f(12)),select(');
  }
  const kernel = '@compute @workgroup_size(64)\nfn ';
  const start = locate(kernel + 'gather(');
  const dispatch = locate('  let compact=', start);
  const index = locate('  let i=job.x;', dispatch);
  const active = locate('  let keep=step>=4u && job.z', index);
  const pose = locate('  var p=(obj.m*', active);
  const sample = locate('  let switched=stripChanged(p);', pose);
  const linked = locate('fn linkedEnergy(', sample);
  const exchange = locate(kernel + 'exchange(', linked);
  const estimate = locate(kernel + 'estimate(', exchange);
  locate('const linkPairs=12u;');
  return [
    code.slice(0, dispatch),
    '  let job=gatherJob(tid.x,step,false);',
    code.slice(index, active),
    code.slice(pose, sample),
    '  referenceGather(i,id,step,p,n,origin,old);',
    '}',
    code.slice(linked, exchange),
    'const referenceRays=6u;',
    'const frozenFixtures=' + Boolean(frozen) + ';',
    'const referenceSalt=' + salt + 'u;',
    reference,
    code.slice(estimate),
  ].join('\n');
}

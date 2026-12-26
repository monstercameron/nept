// Native diagnostic only. The scene is frozen. The weapon still traces rays.
// The test set includes asymmetric patterns and a progressive power failure.
import { createHash } from 'node:crypto';
import { simulate } from './paths.mjs';

export const testMasks = [0x025, 0x12d, 0x32d, 0x36d, 0xb6d, 0xf6d, 0xf7d, 0x846, 0x71a, 0x953];
// Reserve each test mask and its complement, including the two-lamp case.
export function trainingMasks() {
  const reserved = new Set(testMasks.flatMap((m) => [m, m ^ 4095]));
  const masks = new Set([0, 4095]);
  for (let i = 0; i < 12; i++) {
    const m = 1 << i;
    if (reserved.has(m)) continue;
    masks.add(m);
    masks.add(m ^ 4095);
  }
  let seed = 97531;
  while (masks.size < 48) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const m = seed >>> 20;
    if (reserved.has(m)) continue;
    masks.add(m);
    masks.add(m ^ 4095);
  }
  return Array.from(masks);
}

export function freeze(game, width, height) {
  for (let i = -24; i <= 0; i++) simulate(game, 'still', i, width, height);
  return createHash('sha256').update(game.transforms).update(game.frame.subarray(0, 68)).digest('hex');
}

// The dense capture is already settled. Rebuild the one-frame flag from
// the two dense solutions so display history reacts as in estimate().
export function markRelit(previous, current) {
  if (current.length !== previous.length || current.length % 4 !== 0)
    throw Error('Expected matching RGBA lighting fields');
  const out = current.slice();
  const luma = (a, i) => 0.2126 * a[i] + 0.7152 * a[i + 1] + 0.0722 * a[i + 2];
  for (let i = 0; i < out.length; i += 4) {
    const old = luma(previous, i),
      now = luma(current, i);
    if (Math.abs(now - old) > 0.015 * (0.16 + old + now)) out[i + 3] = -1 - current[i + 3];
  }
  return out;
}

export function transferShader(code, terms) {
  if (![13, 19].includes(terms)) throw Error('Expected 13 or 19 coefficients');
  function inject(key, replacement) {
    const a = code.indexOf(key);
    if (a < 0 || a !== code.lastIndexOf(key)) throw Error('Unexpected shader layout at ' + key);
    code = code.replace(key, replacement);
  }
  // Only the weapon writes ray links. For other vertices the buffer holds
  // the fitted RGB response in 13 or 19 aligned pairs of packed halves.
  inject(
    'if f.transportMode.x>0.{\n    for(var k=0u;k<batches;k++){',
    'if id==0u&&f.transportMode.x>0.{\n    for(var k=0u;k<batches;k++){',
  );
  const anchor = 'let reset=step==0u||f.reactive.w>0.;';
  inject(
    anchor,
    anchor +
      `
  if mesh[i].p.w>0. {
    if !reset {newIndirect[i]=prior;return;}
    let on=(~u32(f.anim.w))&4095u;
    var bits=(on<<1u)|1u;
    ${
      terms === 19
        ? `for(var row=0u;row<6u;row++){
      let pair=(on>>(row*2u))&3u;
      if pair==1u||pair==2u {bits|=1u<<(row+13u);}
    }`
        : ''
    }
    var value=vec3f(0);
    while bits!=0u {
      let col=firstTrailingBit(bits);
      let pair=links[i*linkPairs+col/2u];
      let h=select(pair.xy,pair.zw,(col&1u)!=0u);
      value+=vec3f(unpack2x16float(h.x),unpack2x16float(h.y).x);
      bits&=bits-1u;
    }
    newIndirect[i]=vec4f(max(value,vec3f(0)),0.);
    return;
  }`,
  );
  return code;
}

// Diagnostic variants for changing masks, applied only to the native runner.
// Leave the diffuse cache, active strip selection and spatial filter intact.
export function directHistory(code, mode) {
  if (!['age', 'strata'].includes(mode)) throw Error('Unknown fixture trial');
  if (code.includes('let history=f32((fixture<<7u)|samples)/2048.;'))
    throw Error('Direct sample history already integrated. Replay the historical trials at 0ee4419.');
  function replace(anchor, sub) {
    if (!code.includes(anchor) || code.indexOf(anchor) !== code.lastIndexOf(anchor))
      throw Error('Unexpected direct lighting shader at ' + anchor);
    code = code.replace(anchor, sub);
  }
  // A primary estimate changed immediately when the circuit switched, but
  // its weight was based on how many geometric links had been accumulated.
  // Use the low half of powers for a sample count when there is no key.
  // n/256 is exact in a half. The shadow share decodes to zero below one.
  replace(
    'let a=max(1./(1.+min(125.,f32(cursor))),select(.22,.26,id==0u)*moving);',
    `
  let encoded=unpack2x16float(old.powers).x;
  let priorSamples=select(0.,encoded*256.,encoded<1. && !first && !switched && !refresh);
  let samples=min(126.,priorSamples+1.);
  let a=max(1./samples,select(.22,.26,id==0u)*moving);`,
  );
  replace(
    'let power=pack2x16float(vec2f(1.+light.a,practicalEnergy(origin,n)));',
    'let power=pack2x16float(vec2f(select(samples/256.,1.+light.a,screenShadow),practicalEnergy(origin,n)));',
  );
  if (mode === 'strata') {
    // Split each half of the fixture in two only when its cached sample
    // is reset. The two sub-strata still cover the same emitting segment.
    replace(
      'let offset=(strip.z-source.z)*.5;',
      `
    let fresh=f.gi.x==0u || stripChanged(p);
    let offset=select((strip.z-source.z)*.5,(strip.z-source.z)*.25-.295,fresh);`,
    );
    replace(
      'y=white*(.5*stripPower*tubeFalloff(d))*(lightSample(p,n,l-p)+lightSample(p,n,r-p));',
      `
    var taps=lightSample(p,n,l-p)+lightSample(p,n,r-p);
    if fresh {
      let ds=vec3f(0.,0.,.59);
      taps=(taps+lightSample(p,n,l+ds-p)+lightSample(p,n,r+ds-p))*.5;
    }
    y=white*(.5*stripPower*tubeFalloff(d))*taps;`,
    );
    replace(
      'let samples=min(126.,priorSamples+1.);',
      'let samples=min(126.,priorSamples+select(1.,2.,first||switched));',
    );
  }
  return code;
}

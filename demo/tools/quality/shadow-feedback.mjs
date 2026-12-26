// Use exactly the same display filter in the dense comparison, static
// flicker checks and native timing. Fail if the insertion point has drifted.
const original = 'let feedback=select(.978,coeff.y*.96,moving);';
const responsive = `let outside=max(lum(lo-old.rgb),lum(old.rgb-hi));
         let relight=select(0.,smoothstep(.008,.045,outside),receiver && !moving);
         let feedback=select(mix(.978,.14,relight),coeff.y*.96,moving);`;

export function shadowFeedback(code, mode) {
  const variants = { baseline: original, candidate: responsive };
  if (!Object.hasOwn(variants, mode)) throw Error('Unknown shadow feedback');
  const markers = Object.values(variants).filter((text) => code.includes(text));
  if (markers.length !== 1 || code.split(markers[0]).length !== 2)
    throw Error('Expected a single display feedback expression');
  return code.replace(markers[0], variants[mode]);
}

// Retrace every swept region with the same eight full-scene samples. Keep
// the previous-pose binding and the same visibility guard in the comparison.
export function sweptOnly(code) {
  const start = code.indexOf('    var change=0;', code.indexOf('fn recordShadow('));
  const end = code.indexOf('    var sum=0.;', start);
  if (start < 0 || end < start || !code.slice(start, end).includes('blockedBy(tag,lastObjects'))
    throw Error('Missing blocker test');
  return code.slice(0, start) + '    if lastObjects[caster].tint.w<.5 {continue;}\n' + code.slice(end);
}

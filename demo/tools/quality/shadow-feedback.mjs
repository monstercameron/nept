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

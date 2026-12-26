// Cost screen for a checkerboard pilot. Pack active rays into the left half
// so entire warps can skip traversal. No fallback rays or tile ranking here.
export function halfTrace(code) {
  const edits = [
    [
      'let q=vec2i(pixel.xy)*2+phaseOffset();',
      `let cell=vec2i(pixel.xy);
      let phase=(cell.y+i32(f.gi.x>>2u))&1;
      let q=vec2i(2*cell.x+phase,cell.y)*2+phaseOffset();`,
    ],
    ['textureLoad(rayMap,q/2,0)', 'pilotSample(q/2)'],
    ['textureLoad(rayMap,uv/2,0)', 'pilotSample(uv/2)'],
  ];
  for (const [from, to] of edits) {
    if (code.split(from).length !== 2) throw Error('Missing unique trace expression ' + from);
    code = code.replace(from, to);
  }
  return (
    code +
    `
fn pilotSample(cell:vec2i)->vec4f{
  if ((cell.x+cell.y+i32(f.gi.x>>2u))&1)!=0 {return vec4f(0);}
  return textureLoad(rayMap,vec2i(cell.x/2,cell.y),0);
}`
  );
}

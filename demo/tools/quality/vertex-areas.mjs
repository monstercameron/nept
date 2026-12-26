// Integrate at the original object scale. A dense tessellation of a bottle
// must not outweigh an entire floor. Allocate a third of each triangle's
// area to each incident vertex. The scripted weapon is excluded by the scorer.
export function vertexAreas(mesh, count) {
  const v = new Float32Array(mesh, 0, count * 12);
  const f = new Uint32Array(mesh, count * 48);
  if (f.length % 3) throw Error('Expected triangle indices');
  const result = new Float32Array(count);
  for (let k = 0; k < f.length; k += 3) {
    const a = f[k] * 12,
      b = f[k + 1] * 12,
      c = f[k + 2] * 12;
    const ux = v[b] - v[a],
      uy = v[b + 1] - v[a + 1],
      uz = v[b + 2] - v[a + 2];
    const vx = v[c] - v[a],
      vy = v[c + 1] - v[a + 1],
      vz = v[c + 2] - v[a + 2];
    const share = Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 6;
    if (!Number.isFinite(share)) throw Error('Invalid triangle at index ' + k);
    for (let j = k; j < k + 3; j++) result[f[j]] += share;
  }
  return result;
}

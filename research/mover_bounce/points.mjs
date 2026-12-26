// Seeded receiver positions for teaching and testing.
import { box } from './gpu.mjs';

// Mulberry32. One stream per set, independent of Math.random().
export function random(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function direction(rnd) {
  const z = 2 * rnd() - 1,
    a = 2 * Math.PI * rnd(),
    r = Math.sqrt(1 - z * z);
  return [r * Math.cos(a), r * Math.sin(a), z];
}
const inside = (p) => p.every((v, k) => v >= box.lo[k] && v <= box.hi[k]);

export function air(count, seed) {
  const rnd = random(seed),
    out = new Float32Array(count * 8);
  for (let i = 0; i < count; i++) {
    out.set(box.lo.map((v, k) => v + rnd() * (box.hi[k] - v)), i * 8);
    out.set(direction(rnd), i * 8 + 4);
  }
  return out;
}
// Uniform by area on the room shell and furniture, without fabric or props.
export function surface({ attributes: v, faces, cloth }, count, seed) {
  const list = [],
    ends = [];
  let area = 0;
  for (let t = 0; t < faces.length; t += 3) {
    const ids = [faces[t], faces[t + 1], faces[t + 2]];
    if (v[ids[0] * 12 + 3] !== 1 || (ids[0] >= cloth[0] && ids[0] < cloth[1])) continue;
    const [a, b, c] = ids.map((i) => v.subarray(i * 12, i * 12 + 3));
    const e = b.map((x, k) => x - a[k]),
      h = c.map((x, k) => x - a[k]);
    const size = Math.hypot(e[1] * h[2] - e[2] * h[1], e[2] * h[0] - e[0] * h[2], e[0] * h[1] - e[1] * h[0]);
    if (!(size > 0)) continue;
    area += size;
    list.push(ids);
    ends.push(area);
  }
  const rnd = random(seed),
    out = new Float32Array(count * 8);
  for (let i = 0; i < count;) {
    const x = rnd() * area;
    let lo = 0,
      hi = ends.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (ends[mid] <= x) lo = mid + 1;
      else hi = mid;
    }
    const r = Math.sqrt(rnd()),
      s = rnd(),
      w = [1 - r, r * (1 - s), r * s];
    const mix = (o) => [0, 1, 2].map((k) => list[lo].reduce((sum, id, j) => sum + w[j] * v[id * 12 + o + k], 0));
    const p = mix(0),
      n = mix(4),
      len = Math.hypot(...n);
    if (len < 0.01 || !inside(p)) continue;
    out.set(p, i * 8);
    out.set(n.map((q) => q / len), i * 8 + 4);
    i++;
  }
  return out;
}
export const gridSize = [32, 8, 64];
export const axes = [
  [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
];
// Probe order: x fastest, then y, z, and six directions per probe.
export function probes(size = gridSize) {
  const out = [];
  for (let k = 0; k < size[2]; k++)
    for (let j = 0; j < size[1]; j++)
      for (let i = 0; i < size[0]; i++) {
        const p = [i, j, k].map((c, a) => box.lo[a] + (c / (size[a] - 1)) * (box.hi[a] - box.lo[a]));
        for (const n of axes) out.push(...p, 0, ...n, 0);
      }
  return new Float32Array(out);
}
// Diagnostics from query(): paths, misses, back faces, prop hits, capped, close.
// A point inside furniture or outside the shell sees back faces or misses.
export const open = (notes, i) => notes[i * 6 + 1] < 0.02 && notes[i * 6 + 2] < 0.25;

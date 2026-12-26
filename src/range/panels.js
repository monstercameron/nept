import { chainMesh } from './chains.js';

const cache = new WeakMap();
// Printed steel sheets and a neutral frame behind the booths. Looking at
// this wall, +X is left. UV.x in [-3,-2] addresses a separate sRGB atlas.
// UV.x=-4 names flat paint with linear reflectance V.
export const bayWidth = 1.32;
export const panelZ = -2.895;
export const floorY = -1.244;
export const bayX = (i) => (1.5 - i) * bayWidth;

export function rangeMesh(input) {
  const assets = chainMesh(input);
  const { mesh, data } = assets;
  if (data.panels) return assets;
  if (cache.has(mesh)) return { ...assets, ...cache.get(mesh) };
  const vertices = [],
    indices = [];
  const colliders = [...data.colliders];
  function box(x, y, z, w, h, d, paint, art = -1) {
    const center = [x, y, z],
      size = [w, h, d];
    for (let k = 0; k < 3; k++)
      for (const sign of [1, -1]) {
        const n = [0, 0, 0];
        n[k] = sign;
        const a = (k + 1) % 3,
          b = (k + 2) % 3;
        const start = data.vertices + vertices.length / 12;
        const front = k === 2 && sign === 1 && art >= 0;
        for (const t of [-1, 1])
          for (const s of [-1, 1]) {
            const p = center.slice();
            p[k] += sign * size[k] * 0.5;
            p[a] += sign * s * size[a] * 0.5;
            p[b] += t * size[b] * 0.5;
            const u = front ? -3 + (art * 800 + 16 + (1 - s) * 384) / 3200 : -4;
            const v = front ? (16 + (1 - t) * 768) / 1568 : paint;
            vertices.push(...p, 1, ...n, 0, u, v, 0, 0);
          }
        indices.push(start, start + 1, start + 3, start, start + 3, start + 2);
      }
  }
  const wall = -3;
  const height = 2.53;
  const y = floorY + height * 0.5;
  const frame = 0.56;
  const width = 4 * bayWidth;
  const reach = 0.49;
  for (let i = 0; i < 4; i++) {
    const x = bayX(i);
    box(x, y, wall + 0.04, 1.28, height, 0.08, 0.034);
    box(x, y, panelZ - 0.015, 1.236, 2.48, 0.03, 0.165, i);
  }
  for (let i = -2; i <= 2; i++) {
    const x = i * bayWidth;
    box(x, y, wall + reach / 2, 0.052, height, reach, frame);
    colliders.push([x, y, wall + reach / 2, 0.026, height / 2, reach / 2]);
  }
  // Matte epoxy over the slab, with no projecting lip to occlude the bounce.
  box(0, floorY - 0.003, wall + 0.824, width + 0.34, 0.006, 1.648, 0.54);
  box(0, floorY + height + 0.037, wall + 0.095, width + 0.12, 0.074, 0.19, frame);
  colliders.push([0, y, wall + 0.0525, width / 2, height / 2, 0.0525]);

  // Append vertex IDs after the original NeDO range. Insert triangles in
  // the static shell so the GPU BVH and Three.js see the very same faces.
  const total = data.vertices + vertices.length / 12;
  const old = new Uint32Array(mesh, data.vertices * 48);
  const copy = new ArrayBuffer(total * 48 + (old.length + indices.length) * 4);
  new Uint8Array(copy).set(new Uint8Array(mesh, 0, data.vertices * 48));
  new Float32Array(copy, data.vertices * 48, vertices.length).set(vertices);
  const output = new Uint32Array(copy, total * 48);
  const end = data.groups[1].first + data.groups[1].count;
  output.set(old.subarray(0, end));
  output.set(indices, end);
  output.set(old.subarray(end), end + indices.length);
  const groups = data.groups.map((g, id) =>
    id === 0
      ? g
      : id === 1
        ? { ...g, count: g.count + indices.length }
        : { ...g, first: g.first + indices.length },
  );
  const result = {
    mesh: copy,
    data: { ...data, groups, vertices: total, colliders, panels: true, originalVertices: data.vertices },
  };
  cache.set(mesh, result);
  return { ...assets, ...result };
}

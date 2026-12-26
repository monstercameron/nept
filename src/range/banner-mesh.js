import data from './physics-data.json' with { type: 'json' };

export const first = data.firstBanner,
  count = data.banners.length * 384;
export const travel = 0.32;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const minus = (a, b) => a.map((v, k) => v - b[k]);

// Assemble the flattened garment buffers expected by the DungeonFlux kernels.
// The range export already contains the pleated rest positions and their UVs.
export function bannerMesh({ mesh, data: scene }) {
  if (first + count !== (scene.originalVertices ?? scene.vertices))
    throw Error('Re-export the range physics and mesh together');
  const src = new Float32Array(mesh, first * 48, count * 12);
  const indices = new Uint32Array(mesh, scene.vertices * 48);
  const state = new Float32Array(count * 40);
  const geom = [],
    topo = [],
    uv = [],
    pins = [],
    materials = [],
    weights = [],
    dm = [],
    faces = [],
    hinges = [];
  const rows = () => Array.from({ length: count }, () => []);
  const incidence = rows(),
    bend = rows(),
    neighbors = rows();
  const edges = new Map(),
    positions = [];
  for (const [id, { header: h, mass }] of data.banners.entries()) {
    const mu = h[12],
      bulk = h[14];
    materials.push(mu, bulk, (bulk * (1e-10 - 1) - mu) / 2e-10, 0.55, 0, h[28], 0, h[9] > -1 ? h[8] : 0);
    for (let j = 0; j < 384; j++) {
      const i = id * 384 + j,
        base = i * 12,
        pin = Number(j < 16);
      const p = Array.from(src.subarray(base, base + 3));
      positions.push(p);
      for (const slot of [0, 2, 3, 4, 5, 9]) state.set([...p, h[5] - p[1]], (slot * count + i) * 4);
      geom.push(mass[j]);
      uv.push(src[base + 8], src[base + 9], id, pin);
      pins.push((id << 8) | pin);
      neighbors[i].push(i);
    }
  }
  for (let t = 0; t < indices.length; t += 3) {
    if (indices[t] < first || indices[t] >= first + count) continue;
    const tri = [indices[t] - first, indices[t + 1] - first, indices[t + 2] - first];
    const face = faces.length / 3;
    faces.push(...tri);
    const [a, b, c] = tri.map((k) => positions[k]);
    const u = minus(b, a),
      v = minus(c, a),
      len = Math.sqrt(dot(u, u));
    const x = dot(u, v) / len,
      y = Math.sqrt(dot(v, v) - x * x);
    if (!(y > 0)) throw Error('Degenerate banner face');
    dm.push(1 / len, 0, -x / (len * y), 1 / y, len * y * 0.5);
    for (let k = 0; k < 3; k++) {
      const i = tri[k],
        j = tri[(k + 1) % 3],
        opp = tri[(k + 2) % 3];
      incidence[i].push((face << 2) | k);
      const lo = Math.min(i, j),
        hi = Math.max(i, j),
        edge = lo * count + hi;
      if (!edges.has(edge)) {
        edges.set(edge, opp);
        neighbors[i].push(j);
        neighbors[j].push(i);
      } else {
        const h = data.banners[Math.floor(i / 384)].header;
        const delta = minus(positions[i], positions[j]);
        const hinge = [edges.get(edge), opp, lo, hi];
        const id = weights.length;
        hinge.forEach((index, corner) => bend[index].push((id << 2) | corner));
        hinges.push(...hinge);
        weights.push(((h[18] * h[10]) / (6 * h[11])) * Math.sqrt(dot(delta, delta)));
      }
    }
  }
  if (faces.length !== data.banners.length * 15 * 23 * 6) throw Error('Banner topology mismatch');
  function append(a, b) {
    const offset = a.length;
    for (const v of b) a.push(v);
    return offset;
  }
  function csr(rows) {
    const list = [],
      ptr = [0];
    for (const row of rows) {
      list.push(...row);
      ptr.push(list.length);
    }
    return [append(topo, ptr), append(topo, list)];
  }
  const constants = [
    count,
    faces.length / 3,
    weights.length,
    Math.ceil(count / 64),
    ...csr(incidence),
    append(topo, faces),
    ...csr(bend),
    append(topo, hinges),
    ...csr(neighbors),
    append(topo, pins),
    append(geom, dm),
    append(geom, weights),
    append(geom, uv),
    append(geom, materials),
  ];
  return { state, constants, topology: new Uint32Array(topo), geometry: new Float32Array(geom) };
}

// Escape indices point beyond a whole subtree. Propagate the swept bounds
// bottom up, touching only leaves containing cloth and their ancestors.
export function bannerBounds(nodes, tris) {
  const jobs = [];
  for (let j = nodes.length - 8; j >= 0; j -= 8) {
    const leaf = nodes[j + 7];
    if (leaf) {
      let cloth = false;
      for (let i = leaf >> 3; i < (leaf >> 3) + (leaf & 7); i++) {
        if (tris[i * 4] < first || tris[i * 4] >= first + count) continue;
        jobs.push(i);
        cloth = true;
      }
      if (cloth)
        for (let k = 0; k < 3; k++) {
          nodes[j + k] -= travel;
          nodes[j + k + 4] += travel;
        }
    } else {
      const left = j + 8,
        right = nodes[left + 3] * 8;
      for (let k = 0; k < 3; k++) {
        nodes[j + k] = Math.min(nodes[left + k], nodes[right + k]);
        nodes[j + k + 4] = Math.max(nodes[left + k + 4], nodes[right + k + 4]);
      }
    }
  }
  return new Uint32Array(jobs);
}

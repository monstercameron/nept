import * as T from 'three';

// Preorder tree. Each miss jumps to the first node after its subtree.
// Rigid movers share a second tree, traversed in their translated frame.
export function buildTree(vertices, sets, partition) {
  const nodes = [],
    triangles = [];
  function split(items, start, end) {
    const slot = nodes.length;
    nodes.push(null);
    let min = [Infinity, Infinity, Infinity],
      max = [-Infinity, -Infinity, -Infinity];
    let lo = min.slice(),
      hi = max.slice();
    for (let i = start; i < end; i++) {
      const t = items[i];
      for (let k = 0; k < 3; k++) {
        lo[k] = Math.min(lo[k], t[k + 4]);
        hi[k] = Math.max(hi[k], t[k + 4]);
        for (let j = 0; j < 3; j++) {
          const a = vertices[16 * t[j] + k];
          min[k] = Math.min(min[k], a);
          max[k] = Math.max(max[k], a);
        }
      }
    }
    const offset = triangles.length / 4;
    let count = end - start;
    if (count > 5) {
      let mid = partition?.(items, start, end, lo, hi);
      if (!(mid > start && mid < end)) {
        const spans = hi.map((v, i) => v - lo[i]);
        const axis = 4 + spans.indexOf(Math.max(...spans));
        const part = items.slice(start, end).sort((a, b) => a[axis] - b[axis]);
        for (let j = 0; j < part.length; j++) items[start + j] = part[j];
        mid = (start + end) >> 1;
      }
      split(items, start, mid);
      split(items, mid, end);
      count = 0;
    } else {
      for (let j = start; j < end; j++) triangles.push(...items[j].slice(0, 4));
    }
    // GPU node stores the escape index and encoded leaf range as exact floats.
    nodes[slot] = [...min, nodes.length, ...max, count ? offset * 8 + count : 0];
  }
  let cut = 0;
  for (const [i, items] of sets.entries()) {
    if (items.length) split(items, 0, items.length);
    if (!i) cut = nodes.length;
  }
  return { nodes: new Float32Array(nodes.flat()), tris: new Uint32Array(triangles), cut };
}

export function flatten(root) {
  root.updateMatrixWorld(true);
  const v = [],
    sets = [[], []],
    ids = new Map(),
    p = new T.Vector3(),
    n = new T.Vector3();
  root.traverse((o) => {
    if (!o.isMesh) return;
    const g = o.geometry,
      m = o.material,
      a = g.attributes;
    if (!a.normal) g.computeVertexNormals();
    const norm = new T.Matrix3().getNormalMatrix(o.matrixWorld);
    const moving = +!!o.userData.moving;
    const first = v.length / 16;
    const color = m.color.clone();
    const emission = m.emissiveIntensity && m.emissive?.getHex() ? m.emissiveIntensity : 0;
    if (!ids.has(m)) ids.set(m, ids.size + 1);
    const id = o.userData.texture ? o.userData.layer + 1 : ids.get(m);
    for (let j = 0; j < a.position.count; j++) {
      p.fromBufferAttribute(a.position, j).applyMatrix4(o.matrixWorld);
      n.fromBufferAttribute(a.normal, j).applyNormalMatrix(norm);
      const c = color.clone();
      if (a.color) c.multiply(new T.Color().fromBufferAttribute(a.color, j));
      if (o.userData.texture) {
        const { texture, layer } = o.userData;
        const coord = (x) => Math.floor((x - Math.floor(x)) * 256);
        const offset = (layer * 65536 + coord(a.uv.getY(j)) * 256 + coord(a.uv.getX(j))) * 3;
        c.setRGB(...Array.from(texture.subarray(offset, offset + 3), (x) => Math.pow(x / 255, 2.2)));
      }
      v.push(
        ...p.toArray(),
        moving,
        ...n.toArray(),
        m.roughness ?? 0.7,
        ...c.toArray(),
        m.metalness ?? 0,
        emission,
        id,
        a.uv?.getX(j) ?? 0,
        a.uv?.getY(j) ?? 0,
      );
    }
    const index = g.index?.array;
    for (let j = 0; j < (index?.length ?? a.position.count); j += 3) {
      const abc = [0, 1, 2].map((k) => first + (index ? index[j + k] : j + k));
      const center = [0, 1, 2].map((k) => abc.reduce((s, i) => s + v[16 * i + k], 0) / 3);
      sets[moving].push([...abc, id, ...center]);
    }
  });
  if (!sets[0].length) throw new Error('This scene contains no static triangles.');
  const vertices = new Float32Array(v);
  return { ...buildTree(vertices, sets), vertices, count: v.length / 16 };
}

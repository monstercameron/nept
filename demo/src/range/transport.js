import { bannerBounds } from './banner-mesh.js';
import { buildTree } from '../mesh.js';

// Minimize child surface area times triangle count. Median splits on the hall
// mix long walls and thin props, forcing both subtrees to be visited.
function surfacePartition() {
  const bins = 12,
    counts = new Int32Array(bins),
    costs = new Float64Array(bins);
  const boxes = new Float64Array(6 * bins);
  function sweep(first, stop, step, visit) {
    let x = Infinity,
      y = Infinity,
      z = Infinity,
      X = -Infinity,
      Y = -Infinity,
      Z = -Infinity,
      count = 0;
    for (let i = first; i !== stop; i += step) {
      const j = i * 6;
      count += counts[i];
      x = Math.min(x, boxes[j]);
      y = Math.min(y, boxes[j + 1]);
      z = Math.min(z, boxes[j + 2]);
      X = Math.max(X, boxes[j + 3]);
      Y = Math.max(Y, boxes[j + 4]);
      Z = Math.max(Z, boxes[j + 5]);
      const a = X - x,
        b = Y - y,
        c = Z - z;
      visit(i, count ? count * (a * b + a * c + b * c) : Infinity);
    }
  }
  return (items, start, end, lo, hi) => {
    let best = Infinity,
      axis = -1,
      plane = 0;
    for (let k = 0; k < 3; k++) {
      if (hi[k] <= lo[k]) continue;
      const scale = bins / (hi[k] - lo[k]);
      counts.fill(0);
      for (let j = 0; j < boxes.length; j += 6) {
        boxes.fill(Infinity, j, j + 3);
        boxes.fill(-Infinity, j + 3, j + 6);
      }
      for (let i = start; i < end; i++) {
        const t = items[i],
          bin = Math.min(bins - 1, Math.floor((t[k + 4] - lo[k]) * scale)),
          j = bin * 6;
        counts[bin]++;
        for (let d = 0; d < 3; d++) {
          boxes[j + d] = Math.min(boxes[j + d], t[d + 7]);
          boxes[j + d + 3] = Math.max(boxes[j + d + 3], t[d + 10]);
        }
      }
      sweep(0, bins - 1, 1, (i, c) => {
        costs[i] = c;
      });
      sweep(bins - 1, 0, -1, (i, c) => {
        const cost = costs[i - 1] + c;
        if (cost < best) {
          best = cost;
          axis = k + 4;
          plane = lo[k] + i / scale;
        }
      });
    }
    if (axis < 0) return;
    let left = start,
      right = end;
    while (left < right) {
      if (items[left][axis] < plane) {
        left++;
        continue;
      }
      right--;
      const tmp = items[right];
      items[right] = items[left];
      items[left] = tmp;
    }
    return left;
  };
}

// One immutable local BVH per rigid mesh. Only the small object hierarchy
// needs updated world bounds as the rail, pendulum and other bodies move.
export function transportGeometry({ data, mesh, nedo }) {
  const v = new Float32Array(mesh, 0, data.vertices * 12);
  const faces = new Uint32Array(mesh, data.vertices * 48);
  const padded = new Float32Array(data.vertices * 16);
  const adjacent = new Uint32Array(data.vertices * 4);
  const sets = [],
    leaves = [];
  for (let i = 0; i < data.vertices; i++) {
    padded.set(v.subarray(i * 12, i * 12 + 3), i * 16);
    adjacent.fill(i, i * 4, i * 4 + 4);
  }
  let first = data.vertices;
  for (const [id, g] of data.groups.entries()) {
    const items = [];
    for (let j = g.first; j < g.first + g.count; j += 3) {
      const a = faces[j],
        b = faces[j + 1],
        c = faces[j + 2];
      if (id) first = Math.min(first, a, b, c);
      const item = [a, b, c, id];
      for (let k = 0; k < 3; k++) {
        item.push((v[a * 12 + k] + v[b * 12 + k] + v[c * 12 + k]) / 3);
        const i = item[k];
        for (const n of [item[(k + 1) % 3], item[(k + 2) % 3]]) {
          for (let t = i * 4; t < i * 4 + 4; t++) {
            if (adjacent[t] === n) break;
            if (adjacent[t] === i) {
              adjacent[t] = n;
              break;
            }
          }
        }
      }
      if (id) {
        for (const op of [Math.min, Math.max])
          for (let k = 0; k < 3; k++) item.push(op(v[a * 12 + k], v[b * 12 + k], v[c * 12 + k]));
        items.push(item);
      }
    }
    if (id) sets.push(items);
  }
  const { nodes, tris } = buildTree(padded, sets, surfacePartition());
  // Store the intersection operands together in traversal order. The fourth
  // lanes carry the original indices for UV and irradiance interpolation.
  const triangles = new Float32Array(tris.length * 3);
  for (let j = 0; j < tris.length; j += 4) {
    const a = tris[j],
      b = tris[j + 1],
      c = tris[j + 2],
      t = j * 3;
    for (let k = 0; k < 3; k++) {
      const p = v[12 * a + k];
      triangles[t + k] = p;
      triangles[t + 4 + k] = v[12 * b + k] - p;
      triangles[t + 8 + k] = v[12 * c + k] - p;
    }
    triangles[t + 3] = a;
    triangles[t + 7] = b;
    triangles[t + 11] = c;
  }
  const clothJobs = nedo ? bannerBounds(nodes, tris) : null;
  let start = 0;
  for (let id = 1; id < data.groups.length; id++) {
    const center = [],
      extent = [];
    for (let k = 0; k < 3; k++) {
      const a = nodes[start * 8 + k],
        b = nodes[start * 8 + k + 4];
      center.push((a + b) / 2);
      extent.push((b - a) / 2);
    }
    if (id >= 128 || start >= 131072) throw Error('The range BVH tag would lose precision');
    leaves.push({ id, start, center, extent });
    start = nodes[8 * start + 3];
  }
  const tree = [];
  function split(list) {
    const i = tree.length;
    const node = {};
    tree.push(node);
    if (list.length === 1) Object.assign(node, list[0]);
    else {
      const spans = [0, 1, 2].map((k) => {
        const values = list.map((x) => x.center[k]);
        return Math.max(...values) - Math.min(...values);
      });
      const axis = spans.indexOf(Math.max(...spans));
      list.sort((a, b) => a.center[axis] - b.center[axis]);
      const mid = list.length >> 1;
      node.left = split(list.slice(0, mid));
      node.right = split(list.slice(mid));
    }
    node.escape = tree.length;
    return i;
  }
  // Visit the static shell first for early distance pruning.
  split(leaves.slice(0, 1));
  split(leaves.slice(1));
  const bounds = new Float32Array(tree.length * 8);
  const changed = new Float32Array(8);
  function refit(transforms) {
    // Union the previous bounds of removed props and current bounds of respawns.
    changed.set([1e5, 1e5, 1e5, 0, -1e5, -1e5, -1e5, 0]);
    for (let i = tree.length - 1; i >= 0; i--) {
      const node = tree[i],
        off = i * 8;
      bounds[off + 3] = node.escape;
      bounds[off + 7] = node.id ? node.start * 128 + node.id : 0;
      if (node.id) {
        const b = node.id * 20;
        const visible = transforms[b + 19] > 0.5;
        const toggle = node.visible !== undefined && node.visible !== visible;
        node.visible = visible;
        const { center, extent } = node;
        for (let k = 0; k < 3; k++) {
          let c = transforms[b + 12 + k],
            r = 0.0001;
          for (let j = 0; j < 3; j++) {
            const m = transforms[b + j * 4 + k];
            c += m * center[j];
            r += Math.abs(m) * extent[j];
          }
          if (toggle) {
            changed[k] = Math.min(changed[k], visible ? c - r : bounds[off + k]);
            changed[k + 4] = Math.max(changed[k + 4], visible ? c + r : bounds[off + 4 + k]);
            changed[3] = 1;
          }
          bounds[off + k] = visible ? c - r : 1e5;
          bounds[off + 4 + k] = visible ? c + r : 1e5;
        }
      } else
        for (let k = 0; k < 3; k++) {
          bounds[off + k] = Math.min(bounds[8 * node.left + k], bounds[8 * node.right + k]);
          bounds[off + k + 4] = Math.max(bounds[8 * node.left + 4 + k], bounds[8 * node.right + 4 + k]);
        }
    }
    return bounds;
  }
  return { nodes, tris, triangles, clothJobs, first, adjacent, bounds, refit, changed };
}

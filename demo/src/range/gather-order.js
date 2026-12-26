// The shader seeds from the original vertex index. Only permute within
// each phase so the update times stay fixed.
function spread(x) {
  x = Math.min(1023, Math.max(0, Math.floor(x)));
  x = (x | (x << 16)) & 0x030000ff;
  x = (x | (x << 8)) & 0x0300f00f;
  x = (x | (x << 4)) & 0x030c30c3;
  return (x | (x << 2)) & 0x09249249;
}

// High bits of the gather shader's initial azimuth hash.
function sector(index) {
  let h = (Math.imul(index * 29 + 4, 747796405) + 2891336453) >>> 0;
  h = Math.imul((h >>> ((h >>> 28) + 4)) ^ h, 277803737);
  return h >>> 29;
}

function key(v, index, mode) {
  const k = index * 12;
  const x = v[k],
    y = v[k + 1],
    z = v[k + 2];
  const nx = v[k + 4],
    ny = v[k + 5],
    nz = v[k + 6];
  const id = v[k + 3];
  const position = spread((x + 8) * 32) | (spread((y + 2) * 32) << 1) | (spread((z + 3) * 32) << 2);
  if (mode === 'spatial') return position;
  const dominant = Math.max(Math.abs(nx), Math.abs(ny), Math.abs(nz));
  const face =
    Math.abs(ny) === dominant
      ? Number(ny < 0)
      : Math.abs(nx) === dominant
        ? 2 + Number(nx < 0)
        : 4 + Number(nz < 0);
  // The beam and direct rays favor nearby origins. Indirect rays favor
  // similar normals and azimuths. Use object-local bins for the weapon.
  const zone = id === 0 ? 0 : 1 + (position >>> 21);
  const group = (zone * 6 + face) * 8 + sector(index);
  return group * 65536 + ((position >>> 5) & 65535);
}

function reorder(mesh, count, bands, mode) {
  const v = new Float32Array(mesh, 0, 12 * count);
  const keys = new Uint32Array(count);
  for (let i = 0; i < count; i++) keys[i] = key(v, i, mode);
  for (const { start, size, period } of bands) {
    for (let phase = 0; phase < period; phase++) {
      const list = [];
      for (let j = phase; j < size; j += period) list.push(v[12 * (start + j) + 7]);
      list.sort((a, b) => keys[a] - keys[b]);
      for (let j = 0; j < list.length; j++) v[12 * (start + phase + j * period) + 7] = list[j];
    }
  }
}

export function configureTraversal(mesh, count, schedule, mode) {
  if (!['original', 'first', 'direction', 'spatial', 'direction+first', 'spatial+first'].includes(mode))
    throw Error('Unknown traversal mode');
  const order = mode.split('+')[0];
  schedule.setupMs = 0;
  if (order === 'direction' || order === 'spatial') {
    const start = performance.now();
    reorder(mesh, count, schedule.bands, order);
    schedule.setupMs = performance.now() - start;
  }
  schedule.traversal = mode;
  return mode.endsWith('first');
}

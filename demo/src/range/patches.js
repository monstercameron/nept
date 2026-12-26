// Replace flat affine shell quads with a metric grid. Keep original vertex
// IDs and game colliders. Lighting and visible triangles use the same grid.
export function refinePlanes(assets, originalAdjacent, spacing = 0.28) {
  const { data, mesh } = assets;
  if (!Number.isFinite(spacing) || spacing < 0.1) throw Error('Invalid lighting sample spacing');
  const stride = 12;
  const v = new Float32Array(mesh, 0, data.vertices * stride);
  const f = new Uint32Array(mesh, data.vertices * 48);
  const shell = data.groups[1];
  const end = shell.first + shell.count;
  const added = [],
    indices = [],
    adj = [],
    overrides = [];
  const norm = (a) => Math.hypot(v[a], v[a + 1], v[a + 2]);
  const distance = (a, b) => Math.hypot(v[a] - v[b], v[a + 1] - v[b + 1], v[a + 2] - v[b + 2]);
  function split(a, b, c, d) {
    const pa = a * stride,
      pb = b * stride,
      pc = c * stride,
      pd = d * stride;
    const width = distance(pa, pb),
      height = distance(pa, pd);
    if (Math.max(width, height) < spacing || Math.min(width, height) < 0.036) return false;
    // Check that the original two triangles interpolate the exact same plane,
    // texture gradients and normal everywhere before replacing their diagonal.
    for (const k of [0, 1, 2, 8, 9]) {
      if (Math.abs(v[pa + k] + v[pc + k] - v[pb + k] - v[pd + k]) > 2e-5) return false;
    }
    if (norm(pa + 4) < 0.95 || [pb, pc, pd].some((p) => distance(pa + 4, p + 4) > 0.0001)) return false;
    // Shorter spans tend to be trim or furniture. Give them an interior
    // sample even if they are barely wider than the nominal step.
    const step = Math.max(spacing * 0.55, Math.min(spacing, Math.min(width, height) * 0.5));
    const cols = Math.ceil(width / step),
      rows = Math.ceil(height / step);
    if (cols * rows <= 1) return false;
    const ids = new Uint32Array((cols + 1) * (rows + 1));
    const line = cols + 1;
    for (let j = 0; j <= rows; j++)
      for (let i = 0; i <= cols; i++) {
        const k = j * line + i;
        if ((!i || i === cols) && (!j || j === rows)) {
          ids[k] = j ? (i ? c : d) : i ? b : a;
        } else {
          ids[k] = data.vertices + added.length / stride;
          const u = i / cols,
            t = j / rows;
          for (let lane = 0; lane < stride; lane++) {
            const base = v[pa + lane];
            added.push(lane >= 10 ? 0 : base + u * (v[pb + lane] - base) + t * (v[pd + lane] - base));
          }
        }
        if (i && j)
          indices.push(ids[k - line - 1], ids[k - line], ids[k], ids[k - line - 1], ids[k], ids[k - 1]);
      }
    for (let j = 0; j <= rows; j++)
      for (let i = 0; i <= cols; i++) {
        const k = j * line + i,
          id = ids[k];
        const values = [
          ids[k - (i ? 1 : 0)],
          ids[k + (i < cols ? 1 : 0)],
          ids[k - (j ? line : 0)],
          ids[k + (j < rows ? line : 0)],
        ];
        if (id < data.vertices) overrides.push([id, values]);
        else adj.push(...values);
      }
    return true;
  }
  for (let k = shell.first; k < end;) {
    if (
      k + 5 < end &&
      f[k] === f[k + 3] &&
      f[k + 2] === f[k + 4] &&
      split(f[k], f[k + 1], f[k + 2], f[k + 5])
    ) {
      k += 6;
    } else {
      indices.push(f[k], f[k + 1], f[k + 2]);
      k += 3;
    }
  }
  const vertices = data.vertices + added.length / stride;
  const out = new ArrayBuffer(48 * vertices + 4 * (f.length - shell.count + indices.length));
  const verts = new Float32Array(out, 0, vertices * stride),
    faces = new Uint32Array(out, vertices * 48);
  verts.set(v);
  verts.set(added, v.length);
  faces.set(f.subarray(0, shell.first));
  faces.set(indices, shell.first);
  faces.set(f.subarray(end), shell.first + indices.length);
  const delta = indices.length - shell.count;
  const groups = data.groups.map((g, i) =>
    i === 0 ? g : i === 1 ? { ...g, count: indices.length } : { ...g, first: g.first + delta },
  );
  const refinedData = { ...data, groups, vertices, originalVertices: data.originalVertices ?? data.vertices };
  function overrideAdjacency(target) {
    target.set(adj, data.vertices * 4);
    for (const [id, values] of overrides) target.set(values, id * 4);
    return target;
  }
  let adjacent;
  if (originalAdjacent) {
    adjacent = new Uint32Array(vertices * 4);
    adjacent.set(originalAdjacent);
    overrideAdjacency(adjacent);
  }
  return { vertexCount: vertices, data: refinedData, mesh: out, adjacent, overrideAdjacency };
}

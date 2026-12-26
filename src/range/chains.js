import { Matrix4, Quaternion, Vector3 } from 'three';

// The exported chain has one draw range, with two interlocked rings per
// 8 square-section bars and a terminal shackle. Keep the original index
// order and vertex numbers so NeDO, the BVH and shot records agree.
const pair = 8 * 4 * 6;
const cache = new WeakMap();
export function chainMesh(assets) {
  const { data, mesh } = assets;
  if (data.articulated) return assets;
  if (cache.has(mesh)) return { ...assets, ...cache.get(mesh) };
  const copy = mesh.slice(0);
  const pos = new Float32Array(copy, 0, data.vertices * 12);
  const indices = new Uint32Array(copy, data.vertices * 48);
  const groups = data.groups.slice();
  for (const [id, g] of data.groups.entries()) {
    if (g.kind !== 17) continue;
    // The shackle has ten bars. Include any odd final link with it.
    // Keep the shackle with the final pair if the last ring is complete.
    const n = Math.ceil((g.count - 10 * 24) / pair);
    const spans = [];
    for (let j = 0; j < n; j++) {
      const first = g.first + j * pair;
      const count = j === n - 1 ? g.first + g.count - first : pair;
      const part = j === 0 ? id : groups.length;
      if (part >= 128) throw Error('Chain sections exceed the packed BVH object range');
      let top = -Infinity,
        bottom = Infinity;
      for (const vertex of indices.subarray(first, first + count)) {
        const y = pos[vertex * 12 + 1];
        top = Math.max(top, y);
        bottom = Math.min(bottom, y);
        pos[vertex * 12 + 3] = part;
      }
      groups[part] = { ...g, first, count, chainId: id, top, bottom };
      spans.push(part);
    }
    groups[id].spans = spans;
  }
  const result = { mesh: copy, data: { ...data, groups, articulated: true } };
  cache.set(mesh, result);
  return { ...assets, ...result };
}

const down = new Vector3(0, -1, 0);
const pitch = new Matrix4(),
  joint = new Matrix4(),
  local = new Matrix4();
const rotation = new Quaternion();
const delta = new Vector3(),
  origin = new Vector3(),
  rest = new Vector3();

export function resetHanger(groups, disc, chain) {
  const parts = chain.spans.map((id) => groups[id]);
  const top = disc.pivot.y;
  const bottom = disc.home.y + disc.half[0];
  const nodes = Array.from({ length: parts.length + 1 }, (_, i) => {
    const y = i === 0 ? top : i === parts.length ? bottom : (parts[i - 1].bottom + parts[i].top) * 0.5;
    return { y, x: 0, z: 0, vx: 0, vz: 0, world: disc.pivot.clone().setY(y) };
  });
  for (const [i, part] of parts.entries()) {
    part.start = nodes[i].world;
    part.end = nodes[i + 1].world;
  }
  disc.hanger = { parts, nodes, angle: 0, speed: 0 };
}

// The pendulum takes the net impulse. A local transverse disturbance travels
// up the suspended links and reflects from the beam. Opposing forces at the
// two sides of the clasp let the plate pitch independently about its rim.
export function exciteHanger(disc, p, impulse, link) {
  const { nodes } = disc.hanger;
  const n = nodes.length - 1;
  const v = delta.copy(impulse).multiplyScalar(1 / disc.mass);
  if (!link) {
    const lever = disc.half[0] + disc.center.y - p.y;
    disc.hanger.speed += (v.z * lever) / (disc.half[0] ** 2 * 1.25);
  }
  if (link && p.distanceTo(disc.pivot) < 0.002) return;
  const along = link ? Math.round((n * disc.pivot.distanceTo(p)) / (disc.length - disc.half[0])) : n - 1;
  const i = Math.max(1, Math.min(n - 1, along));
  const kick = link ? 11 : -5;
  // The alternating faces of the oval links deflect the transverse pulse.
  const side = i % 2 ? 1 : -1;
  nodes[i].vx += kick * (v.x + 0.65 * side * v.z);
  nodes[i].vz += kick * (v.z - 0.35 * side * v.x);
  if (!link) {
    // The bottom ring jerks against the pin. Excite the longest mode as
    // well as the local response, with zero displacement at both anchors.
    for (let j = 1; j < n; j++) {
      nodes[j].vx += side * 2.25 * v.z * Math.sin((Math.PI * j) / n);
    }
    nodes[i - 1].vx -= 0.68 * kick * side * v.z;
    nodes[i - 1].vz += 0.6 * kick * v.z;
  }
}

export function stepHanger(disc, gravity, dt) {
  const h = disc.hanger;
  const { nodes } = h;
  const damp = Math.exp(-3.25 * dt);
  const tension = gravity * disc.mass;
  // Effective mass per unit length includes the rings and terminal fitting.
  const c2 = Math.min(64, tension / 1.1);
  for (let i = 1; i < nodes.length - 1; i++) {
    const a = nodes[i - 1],
      b = nodes[i],
      c = nodes[i + 1];
    const k = (dt * c2) / Math.max(0.012, (a.y - b.y) * (b.y - c.y));
    b.vx = damp * (b.vx + k * (a.x + c.x - 2 * b.x));
    b.vz = damp * (b.vz + k * (a.z + c.z - 2 * b.z));
  }
  for (let i = 1; i < nodes.length - 1; i++) {
    const b = nodes[i];
    b.x += dt * b.vx;
    b.z += dt * b.vz;
    const max = 0.38 * Math.min(nodes[i - 1].y - b.y, b.y - nodes[i + 1].y);
    const r = Math.hypot(b.x, b.z);
    if (r > max) {
      b.x *= max / r;
      b.z *= max / r;
      b.vx *= -0.18;
      b.vz *= -0.18;
    }
  }
  h.speed -= dt * ((gravity * Math.sin(h.angle)) / (1.25 * disc.half[0]) + 3.8 * h.speed);
  h.angle += dt * h.speed;
  if (Math.abs(h.angle) > 0.95) {
    h.angle = Math.sign(h.angle) * 0.95;
    h.speed *= -0.3;
  }
}

export function poseHanger(game, disc, m, q) {
  const { nodes, parts, angle } = disc.hanger;
  const top = disc.pivot;
  origin.copy(top);
  for (const [i, part] of parts.entries()) {
    const a = nodes[i],
      b = nodes[i + 1];
    const length = a.y - b.y;
    const dx = b.x - a.x,
      dz = b.z - a.z;
    // Preserve each segment length. Bending lifts the payload slightly.
    delta.set(dx, -Math.sqrt(Math.max(0, length * length - dx * dx - dz * dz)), dz);
    delta.applyMatrix4(q);
    b.world.copy(origin).add(delta);
    rotation.setFromUnitVectors(down, delta.normalize());
    local.makeRotationFromQuaternion(rotation);
    local.multiply(joint.makeRotationY((disc.twist * (i + 0.5)) / parts.length));
    rest.copy(top).setY(a.y);
    part.center.copy(part.home).sub(rest).applyMatrix4(local).add(origin);
    game.setPose(part, m, local);
    origin.copy(b.world);
  }
  q.multiply(pitch.makeRotationX(-angle));
  disc.center.copy(down).multiplyScalar(disc.half[0]).applyMatrix4(q).add(origin);
}

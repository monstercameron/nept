import { Vector3, Matrix4 } from 'three';

const lensX = 5.94,
  lensY = -0.79;
const point = new Vector3(),
  forward = new Vector3(),
  right = new Vector3();
const mount = new Matrix4(),
  gun = new Matrix4(),
  bone = new Matrix4();

// Joint zero is the pistol chassis. Its positive X axis points down the
// bore, local Y is up and local Z points right. The slide recoils separately.
function jointTransform(frame, bones, joint) {
  const a = (frame[72] + joint) * 12,
    b = (frame[73] + joint) * 12,
    t = frame[74];
  for (let i = 0; i < 12; i++) {
    const column = i % 4,
      row = Math.floor(i / 4);
    bone.elements[4 * column + row] = bones[a + i] * (1 - t) + bones[b + i] * t;
  }
  mount.fromArray(frame, 16).multiply(gun.fromArray(frame, 48)).multiply(bone);
  return mount;
}

// Joint 2 is the moving barrel. The front ring of its bore sits at these
// coordinates in the shipped pistol mesh, above the chassis-mounted light.
export function barrelTip(frame, bones, out = new Vector3()) {
  return out.set(5.645, 1.058, 0).applyMatrix4(jointTransform(frame, bones, 2));
}
export function flashlightPose(frame, bones, params, offset) {
  jointTransform(frame, bones, 0);
  point.set(lensX, lensY, 0).applyMatrix4(mount);
  forward.set(1, 0.031, -0.008).transformDirection(mount);
  right.set(0.008, 0, 1).transformDirection(mount);
  // Linear interpolation of two rigid bone transforms can introduce shear.
  // Rebuild the perpendicular used for both aiming and depth reprojection.
  right.addScaledVector(forward, -right.dot(forward)).normalize();
  point.toArray(params, offset);
  params[offset + 3] = frame[76] > 0 ? 1 : 0;
  forward.toArray(params, offset + 4);
  params[offset + 7] = 0.34;
  right.toArray(params, offset + 8);
  params[offset + 11] = 0;
}

// Append to the renderer's private mesh after subdivision. This leaves
// collision, NeDO, original pose tables and all exported vertex IDs intact.
export function addFlashlight({ mesh, vertexCount, adjacent }) {
  const verts = [],
    indices = [];
  function vertex(p, n, shade) {
    const id = vertexCount + verts.length / 12;
    verts.push(...p, 0, ...n, 0, -1, shade, 0, 0);
    return id;
  }
  function quad(a, b, c, d) {
    indices.push(a, b, c, a, c, d);
  }
  function box(x, y, z, w, h, d, shade) {
    const p = [x, y, z],
      r = [w / 2, h / 2, d / 2];
    for (let axis = 0; axis < 3; axis++)
      for (const side of [1, -1]) {
        const normal = [0, 0, 0];
        normal[axis] = side;
        const corners = [];
        for (const [u, v] of [
          [-1, -1],
          [1, -1],
          [1, 1],
          [-1, 1],
        ]) {
          const pos = p.slice(),
            j = (axis + 1) % 3,
            k = (axis + 2) % 3;
          pos[axis] += side * r[axis];
          pos[j] += side * u * r[j];
          pos[k] += v * r[k];
          corners.push(vertex(pos, normal, shade));
        }
        quad(...corners);
      }
  }
  function ring(x0, r0, x1, r1, shade) {
    const sides = 24;
    const den = Math.hypot(x1 - x0, r1 - r0);
    let old, first;
    for (let i = 0; i < sides; i++) {
      const a = (2 * Math.PI * i) / sides,
        u = Math.cos(a),
        v = Math.sin(a);
      const n = [(r0 - r1) / den, ((x1 - x0) * u) / den, ((x1 - x0) * v) / den];
      const pair = [
        vertex([x0, lensY + u * r0, v * r0], n, shade),
        vertex([x1, lensY + u * r1, v * r1], n, shade),
      ];
      if (i) quad(old[0], pair[0], pair[1], old[1]);
      else first = pair;
      old = pair;
    }
    quad(old[0], first[0], first[1], old[1]);
  }
  box(4.44, -0.35, 0, 1.86, 0.28, 0.82, 0.055);
  box(4.29, -0.724, 0, 1.61, 0.74, 0.81, 0.026);
  for (const sign of [-1, 1]) {
    box(4.44, -0.25, 0.413 * sign, 1.7, 0.16, 0.105, 0.082);
    box(3.53, -0.68, 0.41 * sign, 0.32, 0.34, 0.11, 0.044);
    for (let i = 0; i < 5; i++) box(4.31 + i * 0.14, -0.72, 0.415 * sign, 0.063, 0.48, 0.05, 0.054);
  }
  ring(4.99, 0.382, 5.24, 0.493, 0.046);
  ring(5.24, 0.493, 5.89, 0.493, 0.039);
  for (const x of [5.27, 5.47, 5.78]) ring(x, 0.514, x + 0.05, 0.514, 0.08);
  ring(5.89, 0.493, lensX, 0.45, 0.082);
  ring(lensX, 0.45, lensX, 0.376, 0.055);
  ring(lensX, 0.376, lensX - 0.054, 0.362, 0.15);
  ring(lensX - 0.054, 0.362, lensX - 0.054, 0.0001, 0.61);
  const count = vertexCount + verts.length / 12;
  const out = new ArrayBuffer(mesh.byteLength + verts.length * 4 + indices.length * 4);
  new Uint8Array(out).set(new Uint8Array(mesh, 0, vertexCount * 48));
  new Float32Array(out, vertexCount * 48, verts.length).set(verts);
  const bytes = new Uint8Array(out);
  const links = new Uint32Array(count * 4);
  links.set(adjacent);
  for (let i = vertexCount; i < count; i++) {
    bytes[i * 48 + 44] = 255;
    links.fill(i, i * 4, i * 4 + 4);
  }
  const faces = new Uint32Array(out, count * 48);
  faces.set(new Uint32Array(mesh, vertexCount * 48));
  faces.set(indices, faces.length - indices.length);
  return { mesh: out, vertexCount: count, adjacent: links };
}

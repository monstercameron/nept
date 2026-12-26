import { Box3, Ray, Vector3, Vector4 } from 'three';

const tint = [
  '#b6aea1',
  '#71bb8a',
  '#dda057',
  '#649ee3',
  '#cee8f9',
  '#ccdded',
  '#cd7135',
  '#a16c39',
  '#ffaf49',
  '#ffdc87',
  '#be8751',
  '#ffda82',
  '#ceaa79',
  '#ff721d',
  '#ffe198',
  '#ffe198',
  '#d1aa73',
  '#ffe198',
  '#efe3ca',
  '#ffe198',
  '#ffe198',
  '#ffe198',
  '#ecd5ad',
  '#f9e3b1',
];

// The HUD has no GPU depth attachment. Reject marks and bodies hidden by
// cover without raycasting the entire hall mesh for every sprite.
function visibility(game) {
  game.cover ??= game.data.colliders.map(
    ([x, y, z, hx, hy, hz]) =>
      new Box3(new Vector3(x - hx, y - hy, z - hz), new Vector3(x + hx, y + hy, z + hz)),
  );
  const ray = new Ray(game.eye),
    hit = new Vector3();
  for (const o of game.groups) {
    if (o.broken || !o.half) continue;
    o.bounds ??= new Box3();
    o.bounds.copy(o.node.geometry.boundingBox).applyMatrix4(o.node.matrixWorld);
  }
  return (point, owner) => {
    const distance = ray.direction.subVectors(point, game.eye).length() - 0.035;
    ray.direction.normalize();
    for (const box of game.cover) {
      if (ray.intersectBox(box, hit) && hit.distanceTo(game.eye) < distance) return false;
    }
    for (const o of game.groups) {
      if (o === owner || !o.bounds || o.broken) continue;
      if (ray.intersectBox(o.bounds, hit) && hit.distanceTo(game.eye) < distance) return false;
    }
    return true;
  };
}

// Transient sprites and hit feedback only. NePT supplies the scene illumination
// from overhead strips, modeled lamps and muzzle flashes.
export function drawEffects(ctx, game, points) {
  const { width: w, height: h } = ctx.canvas,
    cx = w / 2,
    cy = h / 2,
    scale = w / innerWidth;
  ctx.clearRect(0, 0, w, h);
  const q = new Vector4(),
    p = new Vector3(),
    normal = new Vector3();
  const project = (point) => {
    q.set(point.x, point.y, point.z, 1).applyMatrix4(game.vp);
    if (q.w < 0.05 || Math.abs(q.x) > q.w * 1.25 || Math.abs(q.y) > q.w * 1.25) return;
    return [cx * (1 + q.x / q.w), cy * (1 - q.y / q.w), (cx * game.lens.elements[0]) / q.w];
  };
  const visible = (game.marks.length || game.bodies.length) && visibility(game);
  for (const mark of game.marks) {
    if (mark.g.broken) continue;
    const matrix = mark.g.node.matrixWorld;
    p.copy(mark.local).applyMatrix4(matrix);
    normal.copy(mark.normal).transformDirection(matrix);
    if (normal.dot(game.eye) <= normal.dot(p)) continue;
    const screen = project(p);
    if (!screen || !visible(p, mark.g)) continue;
    const [x, y, s] = screen;
    ctx.fillStyle = '#1a100aca';
    ctx.strokeStyle = '#ebbd8288';
    ctx.lineWidth = 0.65 * scale;
    ctx.beginPath();
    ctx.arc(x, y, Math.min(8 * scale, Math.max(1, s * 0.009)), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  for (const bit of game.fx) {
    const age = game.clock - bit.time,
      smoke = bit.kind === 39;
    p.copy(bit.origin).addScaledVector(bit.v, age);
    p.y += smoke ? age * 0.08 : -game.gravity * 0.5 * age * age;
    if (p.y < -1.25) continue;
    const screen = project(p);
    if (!screen) continue;
    const [x, y, s] = screen;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(bit.v.x * age * 11);
    ctx.globalAlpha = Math.max(0, 1 - age / bit.life);
    ctx.fillStyle = tint[bit.kind] || '#ffcf78';
    const r = Math.max(1, bit.size * s);
    if (smoke) {
      ctx.fillStyle = '#e5dbcd29';
      ctx.beginPath();
      ctx.arc(0, 0, r * (1 + age * 3), 0, Math.PI * 2);
      ctx.fill();
    } else ctx.fillRect(-r / 2, -r, r, 2 * r);
    ctx.restore();
  }
  for (const body of game.bodies) {
    const screen = project(body.p);
    if (!screen || !visible(body.p)) continue;
    const [x, y, s] = screen,
      r = Math.max(0.8, body.radius * s);
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(body.asleep ? 1.6 : game.clock * 22);
    if (body.kind === 30) {
      ctx.fillStyle = '#51583a';
      ctx.strokeStyle = '#d3cba1';
      ctx.lineWidth = r * 0.11;
      ctx.beginPath();
      ctx.ellipse(0, 0, r * 0.84, r, 0, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#fff0c4';
      ctx.fillRect(-0.28 * r, -1.22 * r, 0.56 * r, 0.32 * r);
    } else {
      ctx.fillStyle = body.kind === 48 ? '#d8aa55' : '#867f73';
      ctx.fillRect(-r * 0.5, -r, r, 2 * r);
      ctx.fillStyle = '#ffe1a1';
      ctx.fillRect(-r * 0.5, -r, r, r * 0.24);
    }
    ctx.restore();
  }
  const hit = game.clock - game.hitTime;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(scale, scale);
  ctx.shadowColor = '#000';
  ctx.shadowBlur = 3;
  ctx.lineWidth = 1.4;
  if (game.reloading) {
    ctx.strokeStyle = '#ffc04d';
    ctx.beginPath();
    ctx.arc(0, 0, 15, -Math.PI / 2, (game.reloadProgress * 2 - 0.5) * Math.PI);
    ctx.stroke();
  } else {
    if (hit < 0.22) ctx.rotate(Math.PI / 4);
    ctx.strokeStyle = hit < 0.22 ? '#ffbe40' : '#fff';
    ctx.globalAlpha = hit < 0.22 ? 1 - hit / 0.22 : (1 - game.zoom) * (1 - game.sprint) * 0.92;
    const gap = 1.5 + game.spread * 468;
    for (let i = 0; i < 4; i++) {
      ctx.rotate(Math.PI / 2);
      ctx.beginPath();
      ctx.moveTo(gap, 0);
      ctx.lineTo(gap + 8, 0);
      ctx.stroke();
    }
  }
  ctx.restore();
  if (hit < 0.68 && game.awardTime === game.hitTime && points) {
    ctx.save();
    ctx.textAlign = 'center';
    ctx.fillStyle = '#ffe3a1';
    ctx.shadowColor = '#000';
    ctx.shadowBlur = 4;
    ctx.font = 'bold ' + 15 * scale + 'px Segoe UI';
    ctx.globalAlpha = Math.min(1, (0.68 - hit) * 4);
    ctx.fillText(points, cx, cy - (32 + hit * 30) * scale);
    ctx.restore();
  }
}

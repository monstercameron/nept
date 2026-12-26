import * as T from 'three';
const M = T.Matrix4,
  V = T.Vector3;
const clamp = T.MathUtils.clamp;
const materials = new T.MeshBasicMaterial({ side: T.DoubleSide });
const kinetic = new Set([14, 15, 16, 18, 20, 21, 22]);
const soundFor = (k) =>
  k === 8
    ? 'explosion'
    : k <= 4
      ? 'glass_break'
      : k <= 6
        ? 'pot_break'
        : k === 7
          ? 'hit_can'
          : k === 15 || k === 16
            ? 'gong'
            : k === 22 || k === 23 || k === 12
              ? 'hit_card'
              : k === 10
                ? 'hit_wood'
                : 'steel_ding';

export class Shoothouse {
  constructor({ data, mesh, poses }) {
    this.data = data;
    this.poses = poses ? new Float32Array(poses) : null;
    this.vertices = new Float32Array(mesh, 0, data.vertices * 12);
    this.frame = new Float32Array(84);
    this.transforms = new Float32Array(data.groups.length * 20);
    const positions = new T.InterleavedBuffer(this.vertices, 12);
    const indices = new Uint32Array(mesh, data.vertices * 48);
    this.groups = data.groups.map((g, id) => {
      const geo = new T.BufferGeometry();
      geo.setAttribute('position', new T.InterleavedBufferAttribute(positions, 3, 0));
      const ids = indices.subarray(g.first, g.first + g.count);
      geo.setIndex(new T.BufferAttribute(ids, 1));
      geo.boundingBox = new T.Box3();
      const point = new V();
      for (const i of ids)
        geo.boundingBox.expandByPoint(point.fromBufferAttribute(geo.attributes.position, i));
      geo.boundingSphere = geo.boundingBox.getBoundingSphere(new T.Sphere());
      const node = new T.Mesh(geo, materials);
      node.matrixAutoUpdate = false;
      const home = new V(...g.pos);
      const rotation = new M().makeRotationFromQuaternion(new T.Quaternion(...(g.rot || [0, 0, 0, 1])));
      return {
        ...g,
        id,
        home,
        rotation,
        node,
        center: home.clone(),
        unpivot: new M().makeTranslation(...g.pos.map((x) => -x)),
      };
    });
    this.camera = new M();
    this.vp = new M();
    this.lens = new M();
    this.ray = new T.Raycaster();
    this.eye = new V();
    this.forward = new V();
    this.reset();
  }
  resetState() {
    this.eye.set(0, 0.278, 0);
    this.yaw = 0;
    this.pitch = 0;
    this.zoom = 0;
    this.kick = 0;
    this.clock = 0;
    this.elapsed = 0;
    this.score = 0;
    this.hits = 0;
    this.shots = 0;
    this.combo = 0;
    this.ammo = 15;
    this.reserve = 60;
    this.lastShot = -10;
    this.reloadAt = -10;
    this.reloading = false;
    this.blast = null;
    this.hitTime = -10;
    this.moving = false;
    this.run = false;
    this.ended = false;
    this.flashlight = false;
    this.marks = [];
    this.fx = [];
    this.walk = 0;
    this.stride = 0;
    for (const g of this.groups) {
      g.hit = -100;
      g.broken = false;
      g.impulse = 0;
    }
  }
  reset() {
    this.resetState();
    this.physics?.reset(this);
    this.update(0, 16 / 9);
  }
  look(dx, dy) {
    const scale = 0.00175 / (1 + 0.58 * this.zoom);
    this.yaw += dx * scale;
    this.pitch = clamp(this.pitch + dy * scale, -1.28, 1.28);
  }
  move(dt, keys) {
    const x = Number(keys.has('KeyD')) - Number(keys.has('KeyA'));
    const z = Number(keys.has('KeyW')) - Number(keys.has('KeyS'));
    const speed = (dt * (keys.has('ShiftLeft') ? 4.8 : 2.7)) / Math.max(1, Math.hypot(x, z));
    const dx = speed * (Math.cos(this.yaw) * x + Math.sin(this.yaw) * z);
    const dz = speed * (Math.cos(this.yaw) * z - Math.sin(this.yaw) * x);
    const clear = (px, pz) => {
      if (pz < -2.65 || pz > 30.1 || Math.abs(px) > (pz < 6.5 ? 4.35 : 7.23)) return false;
      for (const [a, b, c, hx, hy, hz] of this.data.colliders) {
        if (b - hy > 0.52 || b + hy < -1.2) continue;
        if (Math.abs(px - a) < hx + 0.22 && Math.abs(pz - c) < hz + 0.22) return false;
      }
      for (const g of this.groups) {
        if (!g.half || g.broken || g.home.y - g.half[1] > 0.55 || g.kind === 17) continue;
        if (Math.abs(px - g.center.x) < g.half[0] + 0.21 && Math.abs(pz - g.center.z) < g.half[2] + 0.21)
          return false;
      }
      return true;
    };
    const x0 = this.eye.x,
      z0 = this.eye.z;
    if (clear(this.eye.x + dx, this.eye.z)) this.eye.x += dx;
    if (clear(this.eye.x, this.eye.z + dz)) this.eye.z += dz;
    // Accumulate bob from distance travelled, including sliding along walls.
    // Fade in and out without adding any delay to camera or aiming input.
    const distance = Math.hypot(this.eye.x - x0, this.eye.z - z0);
    this.walk += distance * 3.6;
    this.stride = T.MathUtils.damp(this.stride, Number(distance > 1e-7), 14, dt);
  }
  reload() {
    if (this.ended || this.reloading || !this.reserve || this.ammo === 15) return;
    this.reloadAt = this.clock;
    this.reloading = true;
    this.play?.('reload_mag_out', 0.38);
  }
  shoot() {
    if (this.ended || this.reloading || this.clock - this.lastShot < 0.125) return;
    if (!this.ammo) {
      this.play?.('dry_fire', 0.45);
      this.reload();
      return;
    }
    this.run = true;
    this.shots++;
    this.ammo--;
    this.lastShot = this.clock;
    this.play?.('gunshot', 0.46);
    this.ray.set(this.eye, this.forward);
    const intersections = [];
    for (const g of this.groups.slice(1)) if (!g.broken) g.node.raycast(this.ray, intersections);
    const h = intersections.sort((a, b) => a.distance - b.distance)[0];
    this.kick = 0.021;
    if (!h) {
      this.combo = 0;
      return;
    }
    const g = this.groups.find((o) => o.node === h.object);
    const k = g.kind;
    this.physics?.impact(this, g, h.point, this.forward, 2.9);
    const local = h.point.clone().applyMatrix4(g.node.matrixWorld.clone().invert());
    const valid = k > 0 && ![17, 19, 24, 25, 27].includes(k) && this.clock - g.hit > 0.28;
    if (valid) {
      this.combo = this.clock - this.hitTime < 2.2 ? Math.min(5, this.combo + 1) : 1;
      this.hitTime = this.clock;
      this.hits++;
      g.hit = this.clock;
      g.impulse = Math.sign(h.point.x - g.center.x) || 1;
      const bull = kinetic.has(k) && local.distanceTo(g.home) < Math.max(0.055, g.half[0] * 0.29);
      const points = (bull ? 100 : kinetic.has(k) ? 50 : 25) * this.combo;
      this.score += points;
      this.play?.(soundFor(k), 0.5);
      if (k <= 8 || k === 10 || k === 12 || k === 23 || k === 26 || k === 28) g.broken = true;
      if (k === 8) {
        this.blast = { p: h.point.clone(), time: this.clock };
        for (const o of this.groups)
          if (o.kind > 0 && o.kind <= 7 && !o.broken && o.center.distanceTo(h.point) < 1.3) {
            o.broken = true;
            o.hit = this.clock;
            this.score += 10;
            this.emit(o.center, o.kind);
          }
      }
      this.emit(h.point, k);
      this.onScore?.(points, bull);
    } else {
      this.combo = 0;
      this.play?.('hit_concrete', 0.25);
      this.emit(h.point, 0);
    }
    if (!g.broken) {
      this.marks.push({ g, local, time: this.clock });
      if (this.marks.length > 36) this.marks.shift();
    }
    return { kind: k, valid, point: h.point, group: g };
  }
  emit(position, kind) {
    const force = kind === 8 ? 5 : 2;
    for (let i = 0; i < (kind === 8 ? 65 : kind ? 18 : 7); i++) {
      this.fx.push({
        origin: position.clone(),
        time: this.clock,
        kind,
        v: new V(Math.random() - 0.5, Math.random(), Math.random() - 0.55).multiplyScalar(
          force * (0.5 + Math.random()),
        ),
        size: 0.006 + Math.random() * 0.017,
      });
    }
  }
  update(dt, aspect, aim = false) {
    this.clock += dt;
    if (this.run && !this.ended) this.elapsed += dt;
    if (this.elapsed >= 60 || (!this.ammo && !this.reserve && this.clock - this.lastShot > 0.6))
      this.ended = true;
    const t = this.clock;
    const action = t - this.lastShot;
    let reloadTime = t - this.reloadAt;
    const reloadClip = this.ammo ? 9 : 4;
    if (this.reloading) {
      if (reloadTime >= 1.12 && reloadTime - dt < 1.12) this.play?.('reload_mag_in', 0.48);
      if (!this.ammo && reloadTime >= 1.69 && reloadTime - dt < 1.69) this.play?.('reload_rack', 0.36);
      const [, len, fps] = this.data.clips[reloadClip];
      if (reloadTime >= len / fps) {
        const take = Math.min(15 - this.ammo, this.reserve);
        this.ammo += take;
        this.reserve -= take;
        this.reloading = false;
      }
    }
    this.zoom = T.MathUtils.damp(this.zoom, aim && !this.reloading ? 1 : 0, 17, dt);
    this.kick *= Math.exp(-dt * 17);
    const z = this.zoom;
    this.camera
      .makeRotationFromEuler(new T.Euler(this.pitch - this.kick, this.yaw, 0, 'YXZ'))
      .setPosition(this.eye);
    const gun = new M().makeRotationFromEuler(new T.Euler(-0.00168 * z, 0.00166 * z, -0.17463 * z, 'YXZ'));
    const sway = this.stride * (1 - 0.86 * z);
    gun.setPosition(
      -0.12205 * z + 0.01 * sway * Math.sin(this.walk),
      0.14275 * z + 0.006 * sway * Math.cos(2 * this.walk),
      -0.1 * z,
    );
    const clip = this.reloading ? reloadClip : action < 0.46 ? (this.ammo ? 3 : 6) : this.ammo ? 0 : 8;
    this.packFrame(aspect, gun, clip, this.reloading ? reloadTime : action);
    this.updateGroups(t);
    this.physics?.step(this, dt);
    this.fx = this.fx.filter((p) => t - p.time < 0.95);
  }
  packFrame(aspect, gun, clip, clipTime) {
    const z = this.zoom,
      t = this.clock,
      action = t - this.lastShot;
    this.forward.set(0, 0, 1).transformDirection(this.camera);
    const zoom = (1 + 0.38 * z) / 0.918;
    const px = zoom / Math.max(1, aspect / 1.86),
      py = px * aspect;
    this.lens.set(px, 0, 0, 0, 0, py, 0, 0, 0, 0, 80 / 79.97, -2.4 / 79.97, 0, 0, 1, 0);
    this.vp.copy(this.lens).multiply(this.camera.clone().invert());
    const [start, n, fps] = this.data.clips[clip];
    // Idle has no duplicate end key. Interpolate from its last pose to
    // the first across the final interval. Non-looping actions hold at end.
    const frame = clip === 0 ? (t * fps) % n : Math.min(n - 1, clipTime * fps);
    const a = Math.floor(frame),
      b = clip === 0 ? (a + 1) % n : Math.min(n - 1, a + 1);
    const f = this.frame;
    [this.vp, this.camera, this.lens, gun].forEach((m, i) => f.set(m.elements, i * 16));
    f.set([...this.eye.toArray(), t], 64);
    f[70] = action < 0.07 ? Math.exp(-action * 44) : 0;
    f[71] = 1;
    f.set([(start + a) * this.data.joints, (start + b) * this.data.joints, frame - a, 0], 72);
    f.set([+this.flashlight, this.shots, this.gravity ?? 9.81, 0], 76);
  }
  updateGroups(t) {
    const m = new M(),
      q = new M();
    const groups = this.groups;
    for (const g of groups) {
      const k = g.kind,
        age = t - g.hit;
      if (g.broken && age > 5.5) g.broken = false;
      const p = g.center.copy(g.home);
      q.identity();
      if (k === 19 || k === 18) {
        const near = p.z < 8;
        p.x = near ? 1.72 * Math.sin(t * 0.71 - 0.28) : 2.5 * Math.sin(t * 0.56 + 2.94);
        if (k === 18) q.makeRotationX(-0.85 * Math.sin(age * 11) * Math.exp(-age * 3));
      } else if (k === 17 || k === 15 || k === 16) {
        const disc = k === 17 ? groups[g.id + 1] : g;
        const chain = k === 17 ? g : groups[g.id - 1];
        const pivot = chain.home.y + chain.half[1];
        const theta =
          (disc.kind === 16 ? 0.57 * Math.sin(t * 1.85 + 0.77) : 0.026 * Math.sin(t * 1.5 + disc.id)) +
          0.46 * Math.exp(-(t - disc.hit) * 2.1) * Math.sin((t - disc.hit) * 8) * disc.impulse;
        p.x += Math.sin(theta) * (pivot - p.y);
        p.y = pivot - Math.cos(theta) * (pivot - p.y);
        q.makeRotationZ(theta);
      } else if (k === 20 || k === 21) {
        const hub = groups.find((o) => o.kind === 21).home;
        q.makeRotationZ(t * 0.64 + 0.24);
        p.sub(hub).applyMatrix4(q).add(hub);
      } else if (k === 22 || k === 14) {
        const angle =
          k === 22
            ? -1.48 * clamp(age * 6, 0, 1) * clamp((2.3 - age) * 4, 0, 1)
            : 1.28 * Math.sin(8 * age) * Math.exp(-1.65 * age);
        const h = k === 22 ? -0.47 : 0.4;
        q.makeRotationX(angle);
        p.y += h * (1 - Math.cos(angle));
        p.z -= h * Math.sin(angle);
      } else if ((k === 25 || k <= 7 || k === 12) && Math.abs(p.z - 10.08) < 0.11) {
        p.x = -6.95 + T.MathUtils.euclideanModulo(p.x + 6.95 + t * 0.43, 3.19);
      } else if (g.impulse) q.makeRotationZ(g.impulse * 0.14 * Math.exp(-4 * age) * Math.sin(12 * age));
      this.setPose(g, m, q);
    }
    this.updateLamps();
  }
  setPose(g, m, q) {
    const p = g.center,
      age = this.clock - g.hit;
    m.makeTranslation(p.x, p.y, p.z).multiply(q).multiply(g.rotation).multiply(g.unpivot);
    g.node.matrixWorld.copy(m);
    const flash = Math.exp(-21 * age);
    this.transforms.set(m.elements, g.id * 20);
    this.transforms.set([flash, flash * 0.38, flash * 0.07, g.broken ? 0 : 1], g.id * 20 + 16);
  }
  updateLamps() {
    const groups = this.groups;
    this.frame.set([+!groups[4].broken, +!groups[18].broken, +!groups[28].broken, +!groups[46].broken], 80);
  }
}

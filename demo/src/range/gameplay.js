import { BufferAttribute, MathUtils, Vector3 } from 'three';
import { first as firstBanner, count as bannerVertices } from './banner-mesh.js';
import { rangeMesh } from './panels.js';
import { Shoothouse } from './simulation.js';
import { movePlayer, resetPlayer, recoil, updateView } from './player.js';
import { resetMechanisms, updateMechanisms } from './mechanisms.js';
import { blast, grenade, launch, stepOrdnance, shatter, restoreProps } from './ordnance.js';

// The interactive range is continuous. Native image benchmarks instantiate the
// base class directly and retain synchronous shots and the fixed 60 s round.
export class InteractiveRange extends Shoothouse {
  constructor(assets) {
    super(rangeMesh(assets));
  }
  // The exported positions remain immutable rest coordinates. The wall
  // raycaster gets a private position stream with the last completed pose.
  updateBannerCollision(pose) {
    if (!this.collisionPositions) {
      const positions = new BufferAttribute(new Float32Array(this.data.vertices * 3), 3);
      const shell = this.groups[1].node.geometry;
      const source = shell.attributes.position;
      for (let i = 0; i < this.data.vertices; i++)
        positions.setXYZ(i, source.getX(i), source.getY(i), source.getZ(i));
      shell.setAttribute('position', positions);
      this.collisionPositions = positions;
    }
    for (let i = 0; i < bannerVertices; i++) {
      const j = firstBanner + i;
      const k = pose ? 20 * i : 12 * j;
      const p = pose ?? this.vertices;
      this.collisionPositions.setXYZ(j, p[k], p[k + 1], p[k + 2]);
    }
  }
  resetState() {
    if (this.collisionPositions) this.updateBannerCollision(null);
    super.resetState();
    resetPlayer(this);
    resetMechanisms(this);
    this.cloth?.reset();
    this.lastProjectile = null;
    this.bullets = [];
    this.bodies = [];
    this.waves = [];
    this.blasts = [];
    this.heat = this.nextWisp = 0;
    this.shotUntil = this.comboUntil = -1;
    this.awardTime = -1;
    this.reloadEnd = -1;
    this.reloadProgress = 0;
    this.fireClip = 3;
    this.drawWeapon = true;
    for (const o of this.groups) {
      o.node.userData.groupId = o.chainId ?? o.id;
      o.node.userData.surfaceId = o.id;
    }
  }
  look(dx, dy) {
    const scale = 0.00175 * this.sensitivity * (1 - 0.36 * this.zoom);
    this.turnX += dx * scale;
    this.turnY += dy * scale;
    this.yaw += dx * scale;
    this.pitch = MathUtils.clamp(this.pitch + dy * scale, -1.25, 1.25);
  }
  move(dt, keys) {
    movePlayer(this, dt, keys);
  }
  jump() {
    this.jumpUntil = this.clock + 0.12;
  }
  toggleGravity() {
    this.moon = !this.moon;
    this.gravity = this.moon ? 1.62 : 9.81;
    if (this.moon && this.physics) {
      for (const o of this.groups) {
        if (o.material?.motion !== 1 || o.broken) continue;
        const v = new Vector3(Math.random() * 0.24 - 0.12, 0.85, Math.random() * 0.24 - 0.12);
        const impulse = v.length() * o.material.mass;
        this.physics.impact(this, o, o.center.clone(), v.normalize(), impulse);
      }
    }
  }
  throwGrenade() {
    return grenade(this);
  }
  push() {
    const p = this.eye.clone().addScaledVector(this.forward, 2.2);
    p.y = this.eye.y - 0.6;
    blast(this, p, 4, 45);
  }
  award(points, bull = false) {
    this.combo++;
    this.comboUntil = this.clock + 3.5;
    this.hitTime = this.clock;
    this.awardTime = this.clock;
    const total = points * Math.min(8, this.combo);
    this.score += total;
    this.onScore?.(total, bull);
  }
  // Optional collision notification for rigid bodies that break when dropped.
  collision(o, speed) {
    const k = o.kind;
    const limit =
      k >= 1 && k <= 4
        ? 3.1
        : k === 5
          ? 2.6
          : k === 6
            ? 2.9
            : k === 26 || k === 28
              ? 3.4
              : k === 10
                ? 7.5
                : Infinity;
    if (!o.broken && speed > limit) {
      shatter(this, o);
      if (o.center.y > -5) this.award(25);
    }
  }
  reload() {
    if (this.reloading || !this.reserve || this.ammo === 15) return;
    this.reloadAt = this.clock;
    this.reloading = true;
    this.emptyReload = !this.ammo;
    this.reloadEnd = this.clock + (this.emptyReload ? 2.16 : 1.86);
    this.reloadStage = 0;
    this.seated = false;
    this.shotUntil = -1;
    this.drawWeapon = false;
  }
  shoot() {
    this.shotUntil = this.clock + (this.sprint > 0.35 ? 0.28 : 0.16);
    return this.tryFire();
  }
  tryFire() {
    if (this.reloading && this.seated && this.reloadEnd - this.clock < 0.16) {
      this.reloading = false;
      this.reloadProgress = 0;
    }
    if (this.reloading || this.clock - this.lastShot < 0.09 || this.sprint > 0.35) return;
    this.shotUntil = -1;
    if (!this.ammo) {
      this.play?.('dry_fire', 0.45);
      if (!this.reserve) {
        this.reserve = 60;
        this.combo = 0;
      }
      this.reload();
      return;
    }
    this.run = true;
    this.shots++;
    this.ammo--;
    this.lastShot = this.clock;
    this.drawWeapon = false;
    this.fireClip = !this.ammo ? 6 : this.fireClip === 5 ? 3 : 5;
    this.play?.('gunshot', 0.46, 0.97 + Math.random() * 0.06);
    const shot = launch(this);
    recoil(this);
    return shot;
  }
  updateWeapon() {
    const t = this.clock;
    if (this.reloading) {
      const age = t - this.reloadAt;
      this.reloadProgress = age / (this.reloadEnd - this.reloadAt);
      const stages = [
        [0.45, 'reload_mag_out'],
        [1.31, 'reload_mag_in'],
        [1.77, 'reload_rack'],
      ];
      while (this.reloadStage < (this.emptyReload ? 3 : 2) && age >= stages[this.reloadStage][0]) {
        this.play?.(stages[this.reloadStage][1], 0.46);
        this.reloadStage++;
      }
      if (!this.seated && age >= (this.emptyReload ? 1.82 : 1.37)) {
        const take = Math.min(15 - this.ammo, this.reserve);
        this.ammo += take;
        this.reserve -= take;
        this.seated = true;
      }
      if (t >= this.reloadEnd) {
        this.reloading = false;
        this.reloadProgress = 0;
      }
    }
    if (this.shotUntil > t) this.tryFire();
    if (!this.reserve && this.eye.z < 3.9) this.reserve = 60;
    if (!this.ammo && this.reserve && !this.reloading && t - this.lastShot >= 0.46) this.reload();
  }
  update(dt, aspect, aim = false) {
    this.clock += dt;
    if (this.run) this.elapsed += dt;
    if (this.clock >= this.comboUntil) this.combo = 0;
    const gun = updateView(this, dt, aim);
    this.updateWeapon();
    restoreProps(this, dt);
    updateMechanisms(this, dt);
    this.physics?.step(this, dt);
    stepOrdnance(this, dt);
    this.updateLamps();
    const age = this.clock - this.lastShot;
    const draw = this.drawWeapon && this.clock < 1.6;
    const clip = this.reloading
      ? this.emptyReload
        ? 4
        : 9
      : age < 0.46
        ? this.fireClip
        : draw
          ? 7
          : this.ammo
            ? 0
            : 8;
    this.packFrame(aspect, gun, clip, this.reloading ? this.clock - this.reloadAt : draw ? this.clock : age);
  }
}

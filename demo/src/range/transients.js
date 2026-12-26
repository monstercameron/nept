import { Vector3 } from 'three';
import { maxBlasts, billows, blastLight, blastCloud } from './blasts.js';
import { barrelTip } from './flashlight.js';

// A record contains center/radius, velocity/type, linear color/age and
// effect parameters. Only the leading light records need shadow maps.
const maxJets = 6; // All six propane cylinders can burn during a chain reaction.
export const maxLights = 1 + maxBlasts + 4 + maxJets;
export const shadowSize = 96;
const stride = 16,
  maxBits = 256;
const tints = [
  0xb6aea1, 0x71bb8a, 0xdda057, 0x649ee3, 0xcee8f9, 0xccdded, 0xcd7135, 0xa16c39, 0xffaf49, 0xffdc87,
  0xbe8751, 0xffda82, 0xceaa79, 0xff721d, 0xffe198, 0xffe198, 0xd1aa73, 0xffe198, 0xefe3ca, 0xffe198,
  0xffe198, 0xffe198, 0xecd5ad, 0xf9e3b1,
].map((c) => [16, 8, 0].map((n) => (((c >> n) & 255) / 255) ** 2.2));
const stationary = new Vector3();

export class Transients {
  data = new Float32Array(stride * (maxBits + maxLights + maxBlasts * billows + 1 + 64 + 20));
  center = new Vector3();
  tip = new Vector3();
  count = 0;
  lights = 0;
  slots = new Int32Array(4);
  strengths = new Float32Array(4);

  add(p, r, v, type, red, green, blue, age, seed = 0, life = 0) {
    this.data.set(
      [p.x, p.y, p.z, r, v.x, v.y, v.z, type, red, green, blue, age, seed, life, 0, 0],
      stride * this.count++,
    );
  }

  // Use the same ballistic positions for each streak and its light. Bound
  // shadow cost by sampling four persistent members of the plume. The others
  // contribute to the radiance of their group as they cool.
  pack(frame, poses, { fx: particles = [], marks = [], bodies = [], blasts = [], groups = [] } = {}) {
    const flash = frame[70],
      time = frame[67],
      p = this.center;
    this.count = 0;
    if (flash > 0) {
      const tip = barrelTip(frame, poses, this.tip);
      p.fromArray(frame, 16 + 8)
        .multiplyScalar(0.085)
        .add(tip);
      this.add(p, 4.9, stationary, 0, 9.3 * flash, 4.14 * flash, 1.32 * flash, 0);
    }
    this.waves = 0;
    for (let i = 0; i < Math.min(blasts.length, maxBlasts); i++) blastLight(this, blasts[i], time);
    // Keep blast records consecutive for pressureWarp. Each burning vent
    // then gets one shadow map and the same first-hit bounce as a spark.
    let jets = 0;
    for (const o of groups) {
      if (!o.jet || o.broken || time >= o.igniteAt) continue;
      const age = time - o.jet.start;
      if (age < 0.001) continue;
      const rise = Math.min(1, age * 20);
      const power = rise * (0.64 + 0.065 * Math.sin(41 * age + o.id) + 0.04 * Math.cos(73 * age));
      p.copy(o.jet.origin).addScaledVector(o.jet.direction, 0.095);
      p.y += 0.023;
      this.add(p, 2.25, stationary, 0, power, 0.25 * power, 0.035 * power, age);
      if (++jets === maxJets) break;
    }
    this.slots.fill(-1);
    this.strengths.fill(0);
    const first = Math.max(0, particles.length - maxBits);
    for (let i = particles.length - 1; i >= first; i--) {
      const bit = particles[i];
      if (!bit.spark) continue;
      const age = Math.max(0, time - bit.time);
      const heat = 1 - age / bit.life;
      if (heat < 0.05) continue;
      p.copy(bit.origin).addScaledVector(bit.v, age);
      p.y -= 0.5 * bit.gravity * age * age;
      if (p.y < -1.25) continue;
      const power = bit.spark * heat * heat * 0.047;
      const slot = bit.slot;
      if (this.slots[slot] < 0) {
        this.slots[slot] = this.count;
        this.add(p, 1.36, stationary, 0, 0, 0, 0, age);
      }
      const base = this.slots[slot] * stride;
      if (power > this.strengths[slot]) {
        this.strengths[slot] = power;
        p.toArray(this.data, base);
      }
      this.data[base + 8] += power;
      this.data[base + 9] += power * (0.16 + 0.26 * heat);
      this.data[base + 10] += power * 0.064 * heat;
    }
    this.lights = this.count;
    // Marks use rest-space coordinates. Cloth records hold three vertex
    // indices and barycentric weights in place of a rigid transform.
    for (let i = Math.max(0, marks.length - 64); i < marks.length; i++) {
      const mark = marks[i];
      const id = mark.g.id;
      if (mark.triangle) {
        this.data.set(
          [...mark.triangle, 0.025, ...mark.bary, 7, id, mark.time, -1, 0, 0, 0, 0, 0],
          stride * this.count++,
        );
      } else if (mark.normal) {
        this.add(mark.local, 0.031, mark.normal, 6, id, mark.time, mark.material ?? mark.g.kind, 0);
      }
    }
    for (let i = Math.max(0, bodies.length - 20); i < bodies.length; i++) {
      const body = bodies[i];
      const grenade = body.kind === 30;
      const spin = body.asleep ? 0 : (time - body.end) * (grenade ? 5.8 : 27);
      const angle = body.end * 13;
      p.set(Math.cos(angle) * Math.cos(spin), Math.sin(spin), Math.sin(angle) * Math.cos(spin));
      this.add(body.p, body.radius * 1.5, body.axis ?? p, grenade ? 9 : 8, body.kind, 0, 0, 0);
    }

    for (let i = Math.min(blasts.length, maxBlasts) - 1; i >= 0; i--) blastCloud(this, blasts[i], time);
    for (let i = first; i < particles.length; i++) {
      const bit = particles[i];
      const age = Math.max(0, time - bit.time);
      if (!(age < bit.life)) continue;
      const u = age / bit.life;
      const smoke = bit.kind === 39;
      const gravity = bit.gravity ?? frame[78];
      p.copy(bit.origin).addScaledVector(bit.v, age);
      p.y += smoke ? age * 0.08 : -gravity * 0.5 * age * age;
      if (bit.shard) p.copy(bit.p);
      if (p.y < -1.25) continue;
      if (bit.spark) {
        const heat = 1 - u;
        const e = bit.spark * heat * heat * 48;
        const v = bit.v.clone();
        v.y -= gravity * age;
        this.add(p, bit.size, v, 2, e, e * (0.12 + 0.46 * heat), e * 0.127 * heat * heat, u, age, bit.life);
      } else if (smoke) {
        this.add(p, bit.size * (1 + u * 3.5), bit.v, 3, 0.23, 0.21, 0.19, u, bit.size * 633, bit.life);
      } else if (bit.kind === 8) {
        const e = 3 * (1 - u) ** 2;
        this.add(p, bit.size * 1.8, bit.v, 5, e, e * 0.35, e * 0.047, u, bit.size * 731, bit.life);
      } else {
        this.add(
          p,
          bit.size,
          bit.v,
          4,
          ...(tints[bit.kind] ?? tints[0]),
          u,
          bit.axis ? Math.atan2(bit.axis.x, bit.axis.y) : bit.size * 1436 + age * bit.v.x * 13,
          bit.life,
        );
      }
    }
    if (flash > 0) this.add(this.tip, 0.178, stationary, 1, flash, 0, 0, 1 - flash, frame[77]);
    // The gas vertex shader uses the leading light count to illuminate smoke.
    if (this.count) this.data[15] = this.lights;
    return this.data.subarray(0, stride * this.count);
  }
}

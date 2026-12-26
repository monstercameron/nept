// Error of the live ceiling bounce in the frames after a move or a switch.
// node aftermath.mjs <tag> <check | event | total-event>
// One job per process, so its GPU device and memory are gone before the next.
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { Matrix4, Vector3 } from 'three';
import { openLab, here, allOff, flags } from './gpu.mjs';
import { random } from './points.mjs';

export const reads = [1, 2, 3, 4, 12, 240];
// Replicate r warms up for phases[r] frames and offsets the rays by r.
export const phases = [240, 244, 247, 251, 241, 245, 248, 250];
const jump = (group, shift) => ({ group, shift });
// groups: first and last scored object, also the range the refresh arms force.
export const events = {
  'crate-out': { family: 'crate', groups: [26, 26], jump: jump(26, [-2, 0, 2]), eye: [2.2, 0.5, 7] },
  // Post hoc follow-up. Also refreshes static vertices within `near` metres of both spots.
  'crate-out-near': {
    family: 'follow-up', groups: [26, 26], jump: jump(26, [-2, 0, 2]), eye: [2.2, 0.5, 7],
    near: 1, reads: [1, 2, 3, 4, 12, 30, 60, 120, 240],
  },
  'crate-back': { family: 'crate', groups: [26, 26], jump: jump(26, [-2, 0, 2]), reverse: true, eye: [3.4, 0.6, 6.9] },
  'crate-drop': { family: 'crate', groups: [23, 23], jump: jump(23, [-2, -0.9195, 1.75]), eye: [-1.2, 0.4, 6.6] },
  bottle: { family: 'flight', groups: [8, 8], throw: { v: [0.6, 2, 3.5], spin: 6 }, eye: [-1.1, 0.4, 2.9] },
  can: { family: 'flight', groups: [30, 30], throw: { v: [-1.5, 2.5, -2], spin: 6 }, eye: [1.8, 0.4, 9.8] },
  disc: { family: 'machinery', groups: [55, 55], run: true, eye: [1.4, 0.4, 3.2] },
  wheel: { family: 'machinery', groups: [62, 68], run: true, eye: [-3.3, 0.4, 15.9] },
  belt: { family: 'machinery', groups: [69, 84], run: true, eye: [-3.3, 0.5, 8.6] },
  'cut-2': { family: 'switch', mask: 1 << 2, eye: [0, 0.4, 1.04] },
  'cut-5': { family: 'switch', mask: 1 << 5, eye: [0, 0.4, 1.04] },
  blackout: { family: 'switch', mask: allOff, eye: [0, 0.4, 1.04] },
};

const [tag, choice] = process.argv.slice(2);
const names = Object.keys(events);
if (!/^[a-z0-9_-]+$/i.test(tag ?? '') || !['check', ...names, ...names.map((n) => 'total-' + n)].includes(choice))
  throw Error('Usage: node aftermath.mjs <tag> <check|[total-]' + names.join('|[total-]') + '>');
const dir = here + 'scratch/' + tag + '/';
mkdirSync(dir, { recursive: true });
const revision = execFileSync('git', ['-C', here, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();

// Thirteen object-state arrays: frame 0 is the settled pose.
function poses(lab, event) {
  const { game } = lab,
    rest = lab.rest;
  const list = Array.from({ length: 13 }, () => rest.slice());
  if (event.jump) {
    const { group, shift } = event.jump;
    for (const [i, p] of list.entries())
      if (event.reverse ? i === 0 : i > 0) for (let k = 0; k < 3; k++) p[group * 20 + 12 + k] += shift[k];
  } else if (event.throw) {
    const id = event.groups[0],
      { v, spin } = event.throw;
    const home = new Vector3(...lab.groups[id].home.toArray());
    const start = new Matrix4().fromArray(rest, id * 20);
    for (let i = 1; i < 13; i++) {
      const t = i / 60;
      new Matrix4()
        .makeTranslation(home.x + v[0] * t, home.y + v[1] * t - 4.905 * t * t, home.z + v[2] * t)
        .multiply(new Matrix4().makeRotationX(spin * t))
        .multiply(new Matrix4().makeTranslation(-home.x, -home.y, -home.z))
        .multiply(start)
        .toArray(list[i], id * 20);
    }
  } else if (event.run) {
    // The game's own mechanisms, without Jolt.
    game.reset();
    game.clock = 2;
    game.update(0, 16 / 9, false);
    game.groups[55].speed = 3;
    list[0].set(game.transforms);
    for (let i = 1; i < 13; i++) {
      game.update(1 / 60, 16 / 9, false);
      list[i].set(game.transforms);
    }
    lab.resetView();
  }
  return list;
}
async function open(options) {
  const lab = await openLab(options);
  lab.rest = lab.game.transforms.slice();
  const frame = lab.game.frame.slice();
  // game.update() rewrites the camera, clock and switches. Keep them fixed.
  lab.resetView = () => {
    lab.game.frame.set(frame);
    lab.game.transforms.set(lab.rest);
  };
  return lab;
}
const dense = { movers: true, cloth: true, mode: 'live', keep: 64, rays: 8 };

async function measure(name, event, kind) {
  const total = kind === 'total';
  const file = dir + (total ? 'total-' : '') + name;
  assert(!existsSync(file + '.json'), 'Choose an unused tag for ' + name);
  const start = performance.now();
  const lab = await open({ probe: total ? 'indirect' : 'ceiling', control: true });
  const list = poses(lab, event);
  const mask = event.mask ?? 0,
    moving = Boolean(event.throw || event.run);
  const at = (i) => list[Math.min(i, 12)];
  const seenFrames = event.reads ?? reads;
  const scored = moving ? 4 : 12; // Pose used for visibility, witnesses and the resident arm.
  const a = lab.attributes;
  const reference = { ...dense, mask, flags: 3 | (total ? 0 : flags.noPracticals) };

  // Candidate rows. Tags: 0 moved object or rigid prop, 1 old spot, 2 new spot, 3 far room, 4 ring at 1-2 m.
  const center = (pose) => {
    const [g] = event.groups,
      c = lab.groups[g].home.toArray(),
      r = lab.rest.subarray(g * 20, g * 20 + 16),
      m = pose.subarray(g * 20, g * 20 + 16);
    // Both matrices act on the same mesh. Solve for the mesh point at the rest center.
    const local = new Vector3(...c).applyMatrix4(new Matrix4().fromArray(r).invert());
    return local.applyMatrix4(new Matrix4().fromArray(m)).toArray();
  };
  const spots = event.groups && [center(list[0]), center(at(scored))];
  const far = random(17),
    rows = [],
    tags = [];
  for (let v = 0; v < lab.vertices; v++) {
    const id = a[v * 12 + 3];
    if (Math.hypot(a[v * 12 + 4], a[v * 12 + 5], a[v * 12 + 6]) < 0.01) continue;
    if (id === 1 && !(v >= lab.cloth[0] && v < lab.cloth[1])) {
      const d = (spots ?? []).map((s) => Math.hypot(...s.map((x, k) => x - a[v * 12 + k])));
      const tag = d[0] < 1 && d[0] <= d[1] ? 1 : d[1] < 1 ? 2 : d.every((x) => x > 3) && far() < 0.04 ? 3 : event.near && Math.min(...d) < 2 ? 4 : -1;
      if (tag > 0) rows.push(v), tags.push(tag);
    } else if (event.groups ? id >= event.groups[0] && id <= event.groups[1] : id > 1 && id < lab.groups.length)
      rows.push(v), tags.push(0);
  }
  lab.game.transforms.set(at(scored));
  await lab.solve({ ...reference, seed: 100 });
  const seen = await lab.sees(lab.place(rows), event.eye);

  // One dense answer per distinct pose, in two independent halves.
  const answers = [];
  async function answer(key, pose, options, circuits) {
    lab.game.transforms.set(pose);
    await lab.solve(options);
    const points = lab.place(rows);
    const { records, notes } = await lab.query(points, { paths: 4096, seed: options.seed });
    const out = new Float32Array(rows.length * 6);
    for (let r = 0; r < rows.length; r++)
      for (let h = 0; h < 2; h++)
        for (const c of circuits)
          for (let k = 0; k < 3; k++) out[r * 6 + h * 3 + k] += records[r * 84 + 6 + h * 39 + c * 3 + k];
    answers.push([key, out]);
    return notes;
  }
  const all = Array.from({ length: total ? 13 : 12 }, (_, i) => i);
  const distinct = moving ? [1, 2, 3, 4, 12] : [12];
  for (const i of distinct) await answer('ref-' + i, at(i), { ...reference, seed: 100 + i }, all);
  if (!event.groups) await answer('before', at(0), { ...reference, mask: 0, seed: 130 }, all);
  if (!total) {
    const live = all.filter((k) => !((mask >> k) & 1));
    await answer('room', at(scored), { mode: 'nearest', seed: 131 }, live);
    // All diffuse light at the receivers, for scale. Indirect plus direct.
    await answer('light', at(scored), { ...dense, mask, flags: 3, seed: 132 }, [...all, 12]);
    const d = await lab.direct(),
      light = answers.at(-1)[1];
    rows.forEach((v, r) => {
      for (let c = 0; c < 13; c++)
        for (let k = 0; k < 3; k++) for (const h of [0, 3]) light[r * 6 + h + k] += d[(v * 13 + c) * 4 + k];
    });
  }
  lab.resetView();

  const hold = { pose: at(scored), mask };
  const force = (i, power) => (event.groups && (moving ? i <= 12 : i === 1) ? [...event.groups, 0, power] : [0, 0, 0, 0]);
  const arms = {
    live: { warm: at(0), warmMask: 0, frames: (i) => ({ pose: at(i), mask }) },
    resident: { warm: at(scored), warmMask: mask, frames: () => hold },
  };
  if (event.groups && !total)
    for (const [arm, power] of [['refresh-4', 2], ['refresh-24', 12]])
      arms[arm] = { ...arms.live, frames: (i) => ({ pose: at(i), mask, force: force(i, power) }) };
  if (event.near) {
    const spheres = spots.flatMap((s) => [...s, event.near]);
    arms['near-24'] = {
      ...arms.live,
      frames: (i) => ({ pose: at(i), mask, force: i === 1 ? [...force(1, 12), ...spheres] : [] }),
    };
  }
  // Alternate arm order between phases.
  const chosen = total ? phases.slice(0, 1) : phases;
  for (const [p, warmup] of chosen.entries())
    for (const arm of p % 2 ? Object.keys(arms).reverse() : Object.keys(arms))
      (await lab.play({ ...arms[arm], warmup, salt: p, reads: seenFrames, rows })).forEach((x, i) =>
        answers.push([`${arm}/${p}/${seenFrames[i]}`, x]),
      );
  await lab.dispose();
  const chunk = rows.length * 24;
  writeFileSync(file + '.f32', Buffer.concat(answers.map(([, x]) => Buffer.from(x.buffer, x.byteOffset, chunk))));
  // Vertices forced once, against the vertices the schedule visits in an ordinary frame.
  const cost = { object: 0, near: 0, nearCloth: 0, perFrame: 0 };
  for (let v = 0; v < lab.vertices; v++) {
    const id = a[v * 12 + 3];
    if (id >= lab.groups.length) continue;
    const { kind } = lab.groups[id];
    cost.perFrame += 1 / (!id ? 4 : kind >= 14 && kind <= 22 ? 3 : 12);
    if (event.groups && id >= event.groups[0] && id <= event.groups[1]) cost.object++;
    if (event.near && id === 1 && spots.some((s) => Math.hypot(...s.map((x, k) => x - a[v * 12 + k])) < event.near)) {
      cost.near++;
      if (v >= lab.cloth[0] && v < lab.cloth[1]) cost.nearCloth++;
    }
  }
  const info = {
    cost,
    name, ...event, total, mask, moving, scored, reads: seenFrames, phases: chosen, reference, paths: 4096, spots,
    rows, tags, groups: rows.map((v) => a[v * 12 + 3]), seen: [...seen], arrays: answers.map(([k]) => k),
    revision, adapter: lab.adapter, seconds: (performance.now() - start) / 1000,
  };
  writeFileSync(file + '.json', JSON.stringify(info));
  const shown = seen.filter((s, i) => s && !tags[i]).length;
  console.log(file.split('/').at(-1), tags.filter((t) => !t).length, 'receivers,', shown, 'visible,', info.seconds.toFixed(1) + ' s');
}

if (choice === 'check') {
  // With its switch off, the control build must equal the production build.
  const out = [];
  for (const control of [false, true]) {
    const lab = await open({ probe: 'ceiling', control });
    const list = poses(lab, events['crate-out']);
    const rows = Array.from({ length: lab.vertices }, (_, i) => i);
    out.push(
      await lab.play({
        warm: list[0], warmMask: 0, warmup: 61, reads: [1, 2, 3, 4, 12, 40], rows,
        frames: (i) => ({ pose: list[Math.min(i, 12)], mask: i < 6 ? 0 : 4 }),
      }),
    );
    await lab.dispose();
  }
  const worst = out[0].map((x, i) => x.reduce((m, v, j) => Math.max(m, Math.abs(v - out[1][i][j])), 0));
  const result = { identical: worst.every((w) => w === 0), worst, revision };
  writeFileSync(dir + 'check.json', JSON.stringify(result, null, 2));
  console.log('patched against production, largest difference per read', worst);
  if (!result.identical) process.exit(1);
} else if (choice.startsWith('total-')) await measure(choice.slice(6), events[choice.slice(6)], 'total');
else await measure(choice, events[choice]);
process.exit(0);

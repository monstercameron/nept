// Camera paths use integer frame numbers at 60 Hz. Every run starts with the
// same simulation time and cache state, including lead-in before the first frame.
export const paths = {
  // Development clips span steady and changing geometry and lighting.
  still: { eye: [0, 0.278, 0], at: [0, 0], freeze: true },
  rack: { eye: [-0.12, 0.278, 0.44], at: [-0.16, 0.085], pan: 0.0031 },
  near: { eye: [1.66, 0.278, 3.79], at: [0.025, 0.5], remove: 11 },
  walk: { eye: [-0.5, 0.278, 5.45], at: [0.18, 0.22], velocity: [0.017, 0, 0.036], pan: -0.002 },
  scope: { eye: [-0.3, 0.278, 1.13], at: [-0.32, 0.17], aim: true },
  carousel: { eye: [-2.85, 0.278, 11.12], at: [-0.32, 0.055], pan: 0.00085 },
  steel: { eye: [0.4, 0.278, 2.57], at: [0.18, -0.18] },
  flash: { eye: [0.77, 0.278, 1.58], at: [-0.17, 0.105], fire: true },
  // Independent clips are only used for acceptance and error analysis.
  lane: { eye: [0.25, 0.278, 1.4], at: [-0.1, 0.22], pan: 0.00073 },
  behind: { eye: [2.28, 0.278, 14.37], at: [-2.74, 0.34], velocity: [-0.021, 0, -0.012] },
  left: { eye: [-1.86, 0.278, 3.58], at: [0.15, 0.46], remove: 8 },
  track: { eye: [-3.08, 0.278, 7.58], at: [-0.45, 0.18], pan: -0.0025 },
  sprint: { eye: [0.21, 0.278, -0.59], at: [0.24, 0.185], velocity: [-0.002, 0, 0.068], pan: -0.0044 },
  reload: { eye: [-0.46, 0.278, 2.3], at: [0.36, 0.11], reload: true },
  swing: { eye: [0.1, 0.278, 2.04], at: [0.33, -0.09], pan: 0.0016 },
  lamps: { eye: [0.8, 0.278, 7.31], at: [-0.27, 0.35], remove: 28 },
};
const training = {
  door: { eye: [0.16, 0.278, -0.76], at: [-0.42, 0.08], pan: 0.009 },
  cart: { eye: [1.16, 0.278, 1.75], at: [0.24, 0.18], pan: -0.005 },
  crane: { eye: [1.08, 0.278, 2.63], at: [0.29, -0.14], pan: -0.008 },
  rails: { eye: [-0.23, 0.278, 3.17], at: [-0.12, -0.12] },
  bottles: { eye: [-1.44, 0.278, 3.8], at: [-0.26, 0.54], remove: 7 },
  cans: { eye: [2.14, 0.278, 3.66], at: [-0.17, 0.38], remove: 14 },
  wood: { eye: [2.53, 0.278, 3.42], at: [0.02, 0.52], pan: 0.0017 },
  shelf: { eye: [-2.06, 0.278, 2.98], at: [-0.23, 0.43], pan: 0.003 },
  ads: { eye: [0.85, 0.278, 0.89], at: [-0.15, 0.065], aim: true },
  firing: { eye: [-0.34, 0.278, 1.1], at: [0.37, 0.13], fire: true },
  magazine: { eye: [-0.51, 0.278, 1.97], at: [-0.18, 0.12], reload: true },
  aiming: { eye: [0.28, 0.278, 4.03], at: [0.29, 0.06], pan: -0.0027, aim: true },
  lights: { eye: [0.34, 0.278, 5.52], at: [-0.2, 0.32], velocity: [0.003, 0, 0.021] },
  oblique: { eye: [-0.59, 0.278, 6.06], at: [-0.73, 0.12], pan: 0.0065 },
  lamp: { eye: [0.68, 0.278, 7.06], at: [-0.19, 0.4], remove: 28 },
  reverse: { eye: [0.02, 0.278, 7.07], at: [3.03, 0.22], pan: 0.0042 },
  belt: { eye: [-3.2, 0.278, 8.03], at: [-0.78, 0.13], velocity: [-0.026, 0, 0.006] },
  pulley: { eye: [-3.7, 0.278, 8.74], at: [-0.46, 0.06], pan: -0.0022 },
  right: { eye: [3.07, 0.278, 8.61], at: [0.15, 0.24], pan: 0.0028 },
  counter: { eye: [-1.67, 0.278, 9.57], at: [0.11, 0.15], pan: 0.012 },
  paper: { eye: [1.27, 0.278, 11.15], at: [0.39, 0.23], velocity: [-0.023, 0, 0.011] },
  spinning: { eye: [-2.99, 0.278, 12.8], at: [-0.24, 0.06], pan: -0.0011 },
  sideline: { eye: [2.46, 0.278, 15.11], at: [-2.38, 0.14], pan: -0.0056 },
  turn: { eye: [-1.27, 0.278, 16.48], at: [3.31, 0.28], pan: -0.013 },
};
export const splits = {
  dev: Object.keys(paths).slice(0, 8),
  holdout: Object.keys(paths).slice(8),
  train: Object.keys(training),
};
// Native stress tests. Do not include these in training or the original splits.
const stress = {
  slider: { eye: [1.38, 0.278, 3.62], at: [-0.15, 0.48] },
  vanish: { eye: [2.16, 0.278, 3.43], at: [0.13, 0.4] },
  drift: { eye: [-0.19, 0.278, 1.52], at: [0.09, 0.08] },
  brake: { eye: [-1.1, 0.278, 0.81], at: [-0.29, 0.18] },
  arc: { eye: [-0.12, 0.278, 7.82], at: [0.16, 0.21] },
  pendulum: { eye: [1.82, 0.278, 3.25], at: [0.08, -0.22] },
};
splits.stress = Object.keys(stress);
Object.assign(paths, training, stress);
export function simulate(game, path, i, width, height) {
  const cfg = paths[path];
  if (!cfg) throw Error('Unknown path ' + path);
  const t = Math.max(-8, i);
  game.eye.set(...cfg.eye);
  if (cfg.velocity) {
    const [dx, dy, dz] = cfg.velocity;
    game.eye.x += t * dx;
    game.eye.y += t * dy;
    game.eye.z += t * dz;
  }
  game.yaw = cfg.at[0] + (cfg.pan || 0) * t;
  game.pitch = cfg.at[1];
  const frame = Math.max(0, i);
  if (path === 'drift') game.yaw += 0.0019 * Math.sin(frame * 0.086);
  if (path === 'brake')
    game.yaw += 0.012 * Math.min(28, frame) - 0.015 * Math.min(21, Math.max(0, frame - 52));
  if (path === 'arc') {
    game.yaw += 0.18 * Math.sin(frame * 0.058);
    game.eye.x += 0.38 * Math.sin(frame * 0.044);
    game.pitch += 0.13 * Math.cos(frame * 0.039);
  }
  if (path === 'vanish') {
    const can = game.groups[14];
    can.broken = i >= 20 && i < 62;
    can.hit = can.broken ? game.clock - 1 : -100;
  }
  if (i === 7 && cfg.remove) {
    const prop = game.groups[cfg.remove];
    prop.broken = true;
    prop.hit = game.clock;
  }
  if (cfg.fire && i === 8) game.shoot();
  if (cfg.reload && i === -15) {
    game.ammo = 6;
    game.reload();
  }
  // Reset is detected by time decreasing. Keep frozen time above the next
  // path's first step so that it cannot leak its solved lighting to that path.
  if (cfg.freeze) game.clock = 1;
  game.update(cfg.freeze ? 0 : 1 / 60, width / height, cfg.aim && i >= 4 && i < 28);
  // In this test only, slide the bottle on the table with a fixed camera.
  // The same transform drives raster visibility, BVH refits and lighting.
  if (path === 'slider') {
    const distance = -0.31 + 0.3 * Math.cos((Math.min(72, frame) * Math.PI) / 36);
    game.transforms[20 * 11 + 12] += distance;
  }
  game.frame.set([width, height], 68);
}

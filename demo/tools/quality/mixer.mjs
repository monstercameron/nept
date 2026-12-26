// Shared definitions for the lights-out mixer study. Native diagnostic only.
import { trainingMasks } from './transfer.mjs';

// Two failure orders. Bit i removes ceiling circuit i. Neither was tuned.
export const orders = {
  scatter: [7, 2, 10, 5, 0, 9, 4, 11, 1, 6, 3, 8],
  sweep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
};
export function progression(order) {
  const masks = [0];
  for (const i of order) masks.push(masks.at(-1) | (1 << i));
  return masks;
}
// States with 2 to 10 failures are held out. The first and last steps of any
// order are single-circuit states, which every additive basis must contain.
export const heldOut = [
  ...new Set(Object.values(orders).flatMap((o) => progression(o).slice(2, 11))),
];
export function fitMasks() {
  const reserved = new Set(heldOut.flatMap((m) => [m, m ^ 4095]));
  const singles = Array.from({ length: 12 }, (_, i) => [1 << i, 4095 ^ (1 << i)]).flat();
  return [...new Set([0, 4095, ...singles, ...trainingMasks().filter((m) => !reserved.has(m))])];
}

// One circuit can sit between on and off. The integer part of the mask lane
// stays the outage mask, so every u32() conversion in the renderer is unchanged.
// The fraction carries the circuit index and its power in sixteenths.
export function encodeDim(mask, circuit, level) {
  const q = Math.round(level * 16);
  if (mask & (1 << circuit) || q < 1 || q > 15) throw Error('Dim a live circuit between 0 and 1');
  return mask + (circuit * 16 + q) / 256;
}
export function dimmable(code) {
  const anchor = 'return tubeTint(source)*intensity;';
  if (code.split(anchor).length !== 2) throw Error('Unexpected strip spectrum');
  return code.replace(
    anchor,
    `let lane=u32(fract(f.anim.w)*256.+.5);
  let scale=select(1.,f32(lane&15u)/16.,lane!=0u&&circuit(source)==(1u<<(lane>>4u)));
  return tubeTint(source)*intensity*scale;`,
  );
}

// A crate standing on the floor. Shift it under the third row, or remove it.
export const blocker = { id: 26, shift: [-2, 0, 2] };
export function place(transforms, pose) {
  const q = blocker.id * 20;
  if (pose === 'moved') for (let k = 0; k < 3; k++) transforms[q + 12 + k] += blocker.shift[k];
  else if (pose === 'gone') transforms[q + 19] = 0;
  else if (pose !== 'rest') throw Error('Unknown blocker pose');
}

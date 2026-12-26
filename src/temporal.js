// Eight centered subpixel offsets in pixel units, stratified on both axes.
const offsets = [
  [1, -3],
  [-1, 3],
  [5, 1],
  [-3, -5],
  [-5, 5],
  [-7, -1],
  [3, 7],
  [7, -7],
].map((pair) => pair.map((x) => x / 16));

export function temporalSettings(
  opts,
  step,
  cameraMoving = false,
  previous = [0, 0],
  objectMoving = false,
  height = 1080,
) {
  const level = opts.mode === 4 || opts.layer !== 0 ? 0 : opts.filter;
  if (!level) return { level: 0, jitter: [0, 0, 0, 0] };
  // While orbiting, camera motion already varies the sample positions.
  // Keep subpixel motion below the movement of small specular details.
  const scale = cameraMoving ? 0 : objectMoving ? 0.28 * Math.min(1, height / 1080) : 1;
  const current = offsets[step % 8].map((v) => (scale ? v * scale : 0));
  return { level, jitter: [...current, ...(step ? previous : current)] };
}

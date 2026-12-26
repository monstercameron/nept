// The transport BVH uses seven bits for the group. Slot zero holds the
// count. The remaining entries are swept leaf boxes with the same BVH tags.
const halfStrip = [0.09, 0, 0.32];

export function movingCasters() {
  const regions = new Float32Array(128 * 8);
  let previous;
  return (bounds, valid) => {
    previous ??= new Float32Array(bounds.length);
    let count = 0;
    for (let k = 0; valid && k < bounds.length; k += 8) {
      const tag = bounds[k + 7];
      // Internal nodes, room and visibility toggles need no rigid motion test.
      if ((tag & 127) < 2 || bounds[k] >= 1e5 || previous[k] >= 1e5) continue;
      let changed = false;
      for (let d = 0; d < 3; d++) {
        const i = k + d;
        if (Math.abs(bounds[i] - previous[i]) > 0.001 || Math.abs(bounds[i + 4] - previous[i + 4]) > 0.001)
          changed = true;
      }
      if (!changed) continue;
      const j = ++count * 8;
      for (let d = 0; d < 3; d++) {
        regions[j + d] = Math.min(bounds[k + d], previous[k + d]) - halfStrip[d];
        regions[j + 4 + d] = Math.max(bounds[k + 4 + d], previous[k + 4 + d]) + halfStrip[d];
      }
      regions[j + 7] = tag;
    }
    regions[3] = count;
    previous.set(bounds);
    return regions.subarray(0, 8 * (1 + count));
  };
}

// Batch timestamps, preserving optional passes as zero instead of reusing
// old values from the last frame in which the flashlight or muzzle was lit.
import { writeFileSync } from 'node:fs';

export function tourProfile(device, keys, limit) {
  const count = keys.length * 2;
  const stride = Math.ceil(count / 32) * 256;
  const querySet = device.createQuerySet({ type: 'timestamp', count });
  const data = device.createBuffer({
    size: stride * limit,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  });
  const read = device.createBuffer({
    size: data.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const stamps = Object.fromEntries(
    keys.map((key, i) => [
      key,
      { querySet, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 },
    ]),
  );
  const rows = [];
  let next;
  function stats(rows, hz) {
    if (!rows.length) return null;
    const result = { frames: rows.length };
    for (const key of ['total', ...keys]) {
      const values = rows.map((r) => r[key] ?? 0).sort((a, b) => a - b);
      const avg = values.reduce((a, b) => a + b, 0) / values.length;
      const pct = (p) => values[Math.floor((values.length - 1) * p)];
      result[key] = { mean: +avg.toFixed(4), median: pct(0.5), p95: pct(0.95) };
    }
    result.overBudgetPct = +((100 * rows.filter((r) => r.total > 1000 / hz).length) / rows.length).toFixed(2);
    return result;
  }
  return {
    frame(info) {
      next = { ...info, passes: [] };
    },
    writes(key) {
      next.passes.push(key);
      return stamps[key];
    },
    resolve(enc) {
      enc.resolveQuerySet(querySet, 0, count, data, stride * rows.length);
      rows.push(next);
      next = null;
    },
    async save(dir, summary) {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(data, 0, read, 0, data.size);
      device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const times = new BigUint64Array(read.getMappedRange());
      for (const [i, row] of rows.entries()) {
        const base = (i * stride) / 8;
        let min, max;
        for (const key of row.passes) {
          const j = base + stamps[key].beginningOfPassWriteIndex;
          if (min === undefined || times[j] < min) min = times[j];
          if (max === undefined || times[j + 1] > max) max = times[j + 1];
          row[key] = Number(times[j + 1] - times[j]) / 1e6;
        }
        row.total = Number(max - min) / 1e6;
        delete row.passes;
        if (!(row.total > 0 && row.total < 10000)) throw Error('Invalid GPU timestamp range');
      }
      read.unmap();
      const warm = rows.slice(Math.min(30, Math.floor(rows.length * 0.1))).filter((r) => r.time < 60);
      const budgetHz = summary.rate ?? 60;
      const group = (rows) => stats(rows, budgetHz);
      const report = {
        budgetHz,
        summary,
        all: group(warm),
        events: group(warm.filter((r) => r.switched)),
        flashlight: group(warm.filter((r) => r.lamp && !r.switched)),
        day: group(warm.filter((r) => !r.lamp && !r.switched)),
        muzzle: group(warm.filter((r) => r.flash)),
      };
      writeFileSync(dir + '/gpu.json', JSON.stringify(report, null, 2));
      writeFileSync(dir + '/frames.json', JSON.stringify(rows));
      console.log(report.all);
    },
  };
}

import { readFileSync, writeFileSync } from 'node:fs';
const dir = '.research/range-profile/' + process.argv[2] + '/';
const { width, height, pitch, baseline, current } = JSON.parse(readFileSync(dir + 'profile.json'));
function stats(batches) {
  const rows = batches.flatMap((b) => b.rows);
  const quantile = (key, p) => rows.map((r) => r[key]).sort((a, b) => a - b)[Math.floor(p * rows.length)];
  return {
    frames: rows.length,
    median: quantile('total', 0.5),
    p95: quantile('total', 0.95),
    overBudget: rows.filter((r) => r.total > 1000 / 60).length,
    meanBatchMs: batches.reduce((s, b) => s + b.elapsed, 0) / rows.length,
    passes: Object.fromEntries(
      Object.keys(rows[0])
        .filter((k) => k !== 'total')
        .map((k) => [k, quantile(k, 0.5)]),
    ),
  };
}
function summarize({ paths, parity }) {
  return {
    parity,
    overall: stats(Object.values(paths).flat()),
    views: Object.fromEntries(Object.entries(paths).map(([k, v]) => [k, stats(v)])),
  };
}
const report = { width, height, current: summarize(current) };
if (baseline) {
  report.baseline = summarize(baseline);
  report.images = {};
  for (const view of [...Object.keys(current.paths), 'shot']) {
    const a = readFileSync(dir + 'baseline-' + view + '.raw'),
      b = readFileSync(dir + 'current-' + view + '.raw');
    let sum = 0,
      max = 0,
      changed = 0;
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width * 4; x++) {
        if (x % 4 === 3) continue;
        const i = y * pitch + x,
          d = Math.abs(a[i] - b[i]);
        sum += d * d;
        max = Math.max(max, d);
        changed += Number(d > 0);
      }
    report.images[view] = { rgbRmse: Math.sqrt(sum / (width * height * 3)), max, changed };
  }
}
writeFileSync(dir + 'summary.json', JSON.stringify(report, null, 2));
console.log(report.baseline?.overall, report.current.overall, report.images);

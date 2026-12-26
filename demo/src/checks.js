const panel = document.querySelector('#checks');
panel.open = new URLSearchParams(location.search).has('checks');

function show(row, pass, text) {
  row.dataset.result = pass ? 'pass' : 'fail';
  row.textContent = text;
}

export function updateChecks(metrics) {
  const worst = Math.max(...Object.values(metrics.parity));
  show(document.querySelector('#parityCheck'), worst < 1e-4, 'Network parity · ' + worst.toExponential(1));
  show(
    document.querySelector('#fpsCheck'),
    metrics.fps >= 60,
    '60 FPS target · ' + metrics.fps.toFixed(1) + ' FPS',
  );
}

const results = document.querySelector('#recorded');
fetch('./stability.json')
  .then((r) => r.json())
  .then((data) => {
    for (const run of data) {
      const line = document.createElement('div');
      const reduction = 100 * (1 - run.mean[2] / run.mean[0]);
      show(
        line,
        run.mean[2] < run.mean[0] && run.large[2] < run.large[0],
        run.scene + ' ' + run.motion + ' · ' + run.height + 'p · ' + Math.round(reduction) + '% less',
      );
      const info = document.createElement('small');
      info.textContent = 'Large changes ' + run.large[0].toFixed(3) + '% → ' + run.large[2].toFixed(3) + '%';
      results.append(line, info);
    }
  })
  .catch(() => {
    results.textContent = 'Saved measurements unavailable';
  });

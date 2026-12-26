// Progressive enhancement only: every page reads in full without this file.

// The comparison: the slider, or a drag on the picture, moves the split.
for (const figure of document.querySelectorAll('[data-compare]')) {
  const slider = figure.querySelector('input[type="range"]');
  const stage = figure.querySelector('[data-stage]');
  const picture = stage?.querySelector('img');
  if (!slider || !picture) continue;
  const show = () => {
    figure.style.setProperty('--split', `${slider.value}%`);
    slider.setAttribute('aria-valuetext', `Bottle in place across ${slider.value}% of the picture`);
  };
  const drag = event => {
    const box = picture.getBoundingClientRect();
    slider.value = String(Math.round((event.clientX - box.left) / box.width * 100));
    show();
  };
  slider.addEventListener('input', show);
  stage.addEventListener('pointerdown', event => {
    if (event.button !== 0) return;
    stage.setPointerCapture(event.pointerId);
    drag(event);
  });
  stage.addEventListener('pointermove', event => {
    if (stage.hasPointerCapture(event.pointerId)) drag(event);
  });
  show();
}

// The research index: mark the section being read.
const index = document.querySelector('nav[data-article-index]');
if (index) {
  const entries = [...index.querySelectorAll('a[data-section]')]
    .map(link => ({ link, section: document.getElementById(link.dataset.section) }))
    .filter(entry => entry.section);
  let current = null, queued = false;
  const mark = () => {
    queued = false;
    const atEnd = innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
    const read = entries.filter(entry => entry.section.getBoundingClientRect().top < innerHeight / 3);
    const next = atEnd ? entries.at(-1) : read.at(-1);
    if (next === current) return;
    current?.link.removeAttribute('aria-current');
    current = next;
    if (!current) return;
    current.link.setAttribute('aria-current', 'location');
    // Keep it visible where the index is a sideways row, without moving the page.
    const row = index.getBoundingClientRect(), box = current.link.getBoundingClientRect();
    if (box.left < row.left || box.right > row.right) index.scrollLeft += box.left - row.left - 16;
    if (box.top < row.top || box.bottom > row.bottom) index.scrollTop += box.top - row.top - 16;
  };
  const queue = () => {
    if (!queued) { queued = true; requestAnimationFrame(mark); }
  };
  addEventListener('scroll', queue, { passive: true });
  addEventListener('resize', queue);
  mark();
}

// The article's worked example uses the very same checkpoint as the range.
const predictor = document.querySelector('[data-predictor]');
if (predictor) {
  try {
    const { example } = await import('./predict.js');
    const response = await fetch('../demo/models/networks.json');
    if (!response.ok) throw Error('Missing lighting model');
    const { light } = await response.json();
    const age = predictor.querySelector('input');
    const update = () => {
      const {own, nearby, value} = example(light.weights, Number(age.value));
      predictor.querySelector('output').textContent =
        `Frame ${age.value} · Local weight ${own.toFixed(3)} · Neighbor weight ${nearby.toFixed(3)} · Light ${value.toFixed(4)}`;
    };
    update();
    age.addEventListener('input', update);
    predictor.hidden = false;
  } catch (error) {
    console.warn('Interactive example unavailable', error);
  }
}

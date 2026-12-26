import * as T from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { startGPU } from './gpu.js';
import { makeScene, scenes } from './scenes.js';
import './style.css';
import { updateChecks } from './checks.js';

const $ = (s) => document.getElementById(s);
const opts = { mode: 0, pattern: 1, scene: 0, layer: 0, filter: 2, exposure: 0.91 };
const canvas = $('screen'),
  camera = new T.PerspectiveCamera(42, 1, 0.04, 150);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.13;
controls.minDistance = 0.7;
controls.maxDistance = 35;
controls.maxPolarAngle = Math.PI * 0.95;
const status = $('status');
let engine,
  current,
  playing = true,
  time = 0,
  pending = 0,
  loading = false,
  failure = false;
const metrics = {};
window.nept = { opts, metrics };
function error(e) {
  console.error(e);
  failure = true;
  status.hidden = false;
  status.className = 'error';
  status.textContent = e.message || String(e);
}
window.addEventListener('unhandledrejection', (e) => error(e.reason));
function home() {
  if (!current) return;
  camera.position.fromArray(current.eye);
  controls.target.fromArray(current.target);
  controls.update();
  engine.reset();
}
function resize() {
  if (!engine) return;
  const area = $('stage').getBoundingClientRect();
  let width = Number($('size').value) || Math.min(1536, Math.ceil(area.width * devicePixelRatio));
  const height =
    $('size').value === '0' ? Math.max(2, Math.round((width * area.height) / area.width)) : (width * 9) / 16;
  canvas.style.aspectRatio = width + '/' + height;
  canvas.style.width = Math.min(area.width, (area.height * width) / height) + 'px';
  canvas.style.height = Math.min(area.height, (area.width * height) / width) + 'px';
  camera.aspect = width / height;
  camera.fov =
    2 *
    T.MathUtils.radToDeg(
      Math.atan(Math.tan(T.MathUtils.degToRad(21)) * T.MathUtils.clamp(1.22 / camera.aspect, 1, 1.65)),
    );
  camera.updateProjectionMatrix();
  engine.resize(width, height);
  $('dimensions').textContent = width + ' × ' + height;
}
new ResizeObserver(resize).observe($('stage'));
scenes.forEach((s, i) => $('scene').add(new Option(s, i)));
$('scene').add(new Option('Range 20 · Play', 'range'));
async function selectScene(i) {
  if (!engine || loading || failure) return;
  loading = true;
  opts.scene = (i + scenes.length) % scenes.length;
  $('scene').value = String(opts.scene);
  $('scene').disabled = true;
  status.hidden = false;
  status.textContent = 'Building ' + scenes[opts.scene] + '…';
  await new Promise((r) => setTimeout(r, 20));
  try {
    current = await makeScene(opts.scene);
    time = 0;
    const info = engine.load(current.root);
    metrics.triangles = info.triangles;
    $('triangles').textContent = info.triangles.toLocaleString() + ' triangles';
    home();
    resize();
    status.hidden = true;
  } catch (e) {
    error(e);
  }
  loading = false;
  $('scene').disabled = false;
}
function play(on) {
  playing = on;
  $('play').dataset.on = String(playing);
  $('play').title = playing ? 'Pause motion (Space)' : 'Play motion (Space)';
  $('play').setAttribute('aria-label', $('play').title);
}
let resumeMotion = true;
function restart() {
  const previous = opts.mode;
  opts.mode = Number($('mode').value);
  opts.pattern = Number($('pattern').value);
  opts.layer = Number($('layer').value);
  $('pattern').disabled = opts.mode >= 2 || opts.layer === 3 || opts.layer === 1;
  $('layer').disabled = opts.mode === 4;
  opts.filter = Number($('filter').value);
  $('filter').disabled = opts.mode === 4 || opts.layer !== 0;
  if (opts.mode === 4 && previous !== 4) {
    resumeMotion = playing;
    play(false);
  }
  if (opts.mode !== 4 && previous === 4) play(resumeMotion);
  $('explain').textContent = [
    '90% diffuse prediction · ' + (opts.scene === 1 ? 'Bay' : 'Cornell') + ' reflection network',
    '90% diffuse prediction · fixed lighting and reflection blends',
    'Every vertex and reflective pixel sampled',
    'Screen-space reflections · environment fallback',
    'Four-bounce path tracing · hold the camera still to accumulate',
  ][opts.mode];
  if (opts.mode !== 4 && opts.layer !== 0)
    $('explain').textContent = [
      '',
      'Surface normals',
      'Orange rays sampled · Blue rays skipped',
      'Base colors only · Lighting and reflections off',
    ][opts.layer];
  engine?.reset();
}
$('scene').onchange = (e) => {
  if (e.target.value === 'range') {
    $('scene').value = String(opts.scene);
    location.assign('./?range');
  } else selectScene(Number(e.target.value)).then(restart);
};
function change(delta) {
  selectScene(opts.scene + delta).then(restart);
}
$('prev').onclick = () => change(-1);
$('next').onclick = () => change(1);
$('play').onclick = () => play(!playing);
$('home').onclick = home;
$('full').onclick = () =>
  document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
$('size').onchange = resize;
for (const id of ['mode', 'pattern', 'layer', 'filter']) $(id).onchange = restart;
$('exposure').oninput = (e) => {
  opts.exposure = Number(e.target.value);
  $('ev').textContent = opts.exposure.toFixed(2);
};
window.addEventListener('keydown', (e) => {
  if (e.target.matches('input,select,button')) return;
  if (e.code === 'Space') {
    e.preventDefault();
    play(!playing);
  }
  if (e.code === 'KeyR') home();
  if (e.code === 'ArrowRight') change(1);
  if (e.code === 'ArrowLeft') change(-1);
});
let last = performance.now(),
  period = last,
  frames = 0;
function render(now) {
  if (failure) return;
  requestAnimationFrame(render);
  if (!current || loading) {
    last = now;
    return;
  }
  // Count time spent waiting for the GPU. Cap long background-tab gaps.
  if (pending > 1) return;
  const dt = Math.min(0.125, (now - last) / 1000);
  last = now;
  if (playing) time += dt;
  controls.update();
  Object.assign(metrics, engine.draw(camera, current, opts, time));
  pending++;
  engine.device.queue.onSubmittedWorkDone().then(() => pending--);
  frames++;
  if (now - period >= 500) {
    metrics.fps = (1000 * frames) / (now - period);
    period = now;
    frames = 0;
    $('fps').textContent = metrics.fps.toFixed(0);
    updateChecks(metrics);
    $('ms').textContent = metrics.gpuMS
      ? metrics.gpuMS.toFixed(2) + ' ms GPU'
      : engine.timer
        ? 'Timing…'
        : 'GPU timer unavailable';
    if (opts.mode === 4)
      $('explain').textContent =
        'Four-bounce reference · ' + Math.min(1024, metrics.accum) + ' samples per pixel';
  }
}
async function boot() {
  play(true);
  restart();
  engine = await startGPU(canvas, error);
  metrics.parity = engine.parity;
  metrics.vendor = engine.vendor;
  $('device').textContent = (engine.vendor || 'GPU').toUpperCase() + ' · WebGPU';
  resize();
  await selectScene(0);
  requestAnimationFrame(render);
}
boot().catch(error);

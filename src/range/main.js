import { createRangeRenderer, loadRange } from './renderer.js';
import { InteractiveRange } from './gameplay.js';
import { createRangePhysics } from './physics.js';
import { RangeTour } from './tour.js';
import { drawEffects } from './effects.js';
import { createMonitor } from './performance.js';
import markup from './range.html?raw';
import './range.css';

document.body.innerHTML = markup;
document.title = 'Range 20 · NePT Shoothouse';
const $ = (id) => document.getElementById(id);
const canvas = $('world'),
  overlay = $('effects'),
  ctx = overlay.getContext('2d');
const keys = new Set();
let game,
  renderer,
  tour,
  active = false,
  aim = false,
  paused = false,
  failed = false,
  muted = false;
let last = 0,
  pending = 0,
  drag = null,
  limited = false,
  points = '',
  status = '',
  statusUntil = -1;
const monitor = createMonitor($('monitor'));
let refresh = false;
const locked = () => document.pointerLockElement === canvas;
const player = new Map();
function sound(name, volume, pitch = 1) {
  if (!active || muted) return;
  if (!player.has(name)) player.set(name, new Audio('./range/' + name + '.wav'));
  const audio = player.get(name);
  if (!audio.paused && audio.currentTime < 0.035) return;
  audio.volume = volume;
  audio.preservesPitch = false;
  audio.playbackRate = pitch;
  audio.currentTime = 0;
  audio.play().catch(() => {});
}
function resize() {
  if (!renderer) return;
  const ratio = Math.min(
    devicePixelRatio,
    1920 / innerWidth,
    Math.sqrt(2100000 / (innerWidth * innerHeight)),
    2,
  );
  const w = Math.max(2, Math.round(innerWidth * ratio)),
    h = Math.max(2, Math.round(innerHeight * ratio));
  renderer.resize(w, h);
  overlay.width = w;
  overlay.height = h;
  game.frame.set([w, h], 68);
  if (paused) {
    game.update(0, w / h, aim);
    refresh = true;
    hud();
  }
}
function fail(e) {
  failed = true;
  console.error(e);
  $('loading').hidden = false;
  $('loading').textContent = String(e.message || e);
}
function enter() {
  if (!renderer || active) return;
  if (!paused) reset();
  active = true;
  paused = false;
  canvas.focus();
  $('instructions').hidden = true;
  try {
    canvas.requestPointerLock()?.catch(() => {
      limited = true;
    });
  } catch {
    limited = true;
  }
}
function pause() {
  if (!active) return;
  keys.clear();
  drag = null;
  aim = false;
  active = false;
  paused = true;
  for (const clip of player.values()) clip.pause();
  game.shotUntil = -1;
  $('instructions').hidden = false;
  $('start').textContent = 'Resume';
  $('watch').hidden = false;
  $('note').hidden = true;
}
function reset() {
  if (!tour || !renderer) return;
  tour.restart();
  aim = false;
  drag = null;
  keys.clear();
  points = '';
  statusUntil = -1;
  renderer.restart();
  if (paused) {
    game.update(0, canvas.width / canvas.height);
    refresh = true;
    hud();
  }
}
function fire() {
  game.update(0, canvas.width / canvas.height, aim);
  game.shoot();
}
$('start').onclick = enter;
$('reset').onclick = reset;
$('watch').onclick = () => {
  paused = false;
  reset();
  $('watch').hidden = true;
  $('start').textContent = 'Enter range';
};
$('audio').onclick = () => {
  muted = !muted;
  if (muted) for (const clip of player.values()) clip.pause();
  $('audio').classList.toggle('muted', muted);
  $('audio').setAttribute('aria-pressed', String(muted));
};
$('fullscreen').onclick = () =>
  document.fullscreenElement
    ? document.exitFullscreen()
    : document.documentElement.requestFullscreen().catch(() => {});
window.addEventListener('resize', resize);
document.addEventListener('pointerlockchange', () => {
  document.body.classList.toggle('locked', locked());
  if (!locked()) pause();
  else limited = false;
});
document.addEventListener('pointerlockerror', () => {
  limited = true;
});
window.addEventListener('blur', () => {
  if (locked()) document.exitPointerLock();
  pause();
});
const enterKeys = [
  'KeyW',
  'KeyA',
  'KeyS',
  'KeyD',
  'Enter',
  'Space',
  'ArrowLeft',
  'ArrowRight',
  'ArrowUp',
  'ArrowDown',
];
window.addEventListener('keydown', (e) => {
  if (!renderer || e.altKey || e.metaKey || (e.ctrlKey && !active)) return;
  if (e.code === 'Escape') {
    pause();
    return;
  }
  if (e.repeat) return;
  if (e.code === 'KeyX' || e.code === 'F5') {
    e.preventDefault();
    reset();
    return;
  }
  if (e.code === 'KeyH') $('monitor').hidden = !$('monitor').hidden;
  if (e.code === 'KeyL' && !paused) {
    game.flashlight = !game.flashlight;
    if (!active) tour.flashlightOverride = game.flashlight;
    status = game.flashlight ? 'Flashlight on' : 'Flashlight off';
    statusUntil = game.clock + 0.85;
    return;
  }
  if (e.code === 'KeyF') $('fullscreen').click();
  if (e.code === 'KeyM' || e.code === 'KeyK') $('audio').click();
  if (!active && enterKeys.includes(e.code)) {
    if (e.target.closest('button,a,summary') && ['Enter', 'Space'].includes(e.code)) return;
    e.preventDefault();
    enter();
  }
  if (!active) return;
  keys.add(e.code);
  if (e.ctrlKey || enterKeys.includes(e.code)) e.preventDefault();
  if (e.code === 'KeyR') game.reload();
  if (e.code === 'Space') game.jump();
  if (e.code === 'KeyV') game.toggleGravity();
  if (e.code === 'KeyG' || e.code === 'KeyT') {
    game.update(0, canvas.width / canvas.height, aim);
    if (e.code === 'KeyG') game.throwGrenade();
    else game.push();
  }
  if (e.code === 'BracketLeft' || e.code === 'BracketRight') {
    game.sensitivity = Math.max(
      0.25,
      Math.min(4, game.sensitivity * (e.code === 'BracketLeft' ? 1 / 1.1 : 1.1)),
    );
    status = 'Mouse speed  ' + game.sensitivity.toFixed(2) + '×';
    statusUntil = game.clock + 1.2;
  }
});
window.addEventListener('keyup', (e) => keys.delete(e.code));
canvas.oncontextmenu = (e) => e.preventDefault();
canvas.onpointerdown = (e) => {
  if (!renderer) return;
  if (!active) {
    enter();
    return;
  }
  if (e.button === 2) {
    aim = true;
    return;
  }
  if (e.button !== 0) return;
  if (locked()) fire();
  else {
    drag = { x: e.clientX, y: e.clientY, dist: 0 };
    canvas.setPointerCapture(e.pointerId);
  }
};
document.addEventListener('mousemove', (e) => {
  if (active && locked()) game.look(e.movementX, e.movementY);
});
canvas.onpointermove = (e) => {
  if (!drag || locked()) return;
  const dx = e.clientX - drag.x,
    dy = e.clientY - drag.y;
  drag.dist += Math.abs(dx) + Math.abs(dy);
  drag.x = e.clientX;
  drag.y = e.clientY;
  game.look(dx * 2, dy * 2);
};
window.addEventListener('pointerup', (e) => {
  if (e.button === 2) aim = false;
  if (e.button === 0 && drag) {
    if (drag.dist < 4 && active && !locked()) fire();
    drag = null;
  }
});
canvas.onpointercancel = () => {
  drag = null;
  aim = false;
};

function hud() {
  drawEffects(ctx, game, points);
  $('points').textContent = game.score;
  $('combo').textContent = game.combo > 1 ? '×' + Math.min(game.combo, 8) : '';
  $('moon').hidden = !game.moon;
  const seconds = Math.floor(active || paused ? game.elapsed : tour.time);
  $('timer').textContent =
    String(Math.floor(seconds / 60)).padStart(2, '0') + ':' + String(seconds % 60).padStart(2, '0');
  $('ammo').textContent = game.ammo;
  $('reserve').textContent = game.reserve;
  $('ammo').classList.toggle('low', game.ammo <= 3);
  const message = game.reloading
    ? 'Reloading…'
    : game.clock < statusUntil
      ? status
      : !game.ammo
        ? 'R  ·  Reload'
        : limited
          ? 'Drag to look  ·  Click to fire  ·  Esc to pause'
          : '';
  $('note').hidden = !active || !message;
  $('note').textContent = message;
}
function tick(now) {
  if (failed) return;
  requestAnimationFrame(tick);
  if (pending >= 2) return;
  const dt = last ? Math.min(active ? 0.05 : 0.1, (now - last) / 1000) : 0;
  last = now;
  if (paused) {
    monitor(now, false);
    if (refresh) {
      renderer.draw(game.frame, game.transforms);
      refresh = false;
    }
    return;
  }
  const aspect = canvas.width / canvas.height;
  if (active) {
    game.move(dt, keys);
    game.update(dt, aspect, aim);
  } else {
    const lap = tour.laps;
    tour.step(dt, aspect);
    if (lap !== tour.laps) renderer.restart();
  }
  renderer.draw(game.frame, game.transforms);
  refresh = false;
  hud();
  pending++;
  renderer.device.queue.onSubmittedWorkDone().then(() => pending--);
  const reading = monitor(now, true);
  if (reading) Object.assign(window.range, reading);
}
async function boot() {
  const assets = await loadRange();
  game = new InteractiveRange(assets);
  game.play = sound;
  game.physics = await createRangePhysics(game);
  const seed = new URLSearchParams(location.search).get('seed');
  tour = new RangeTour(game, seed === null ? undefined : Number(seed) >>> 0);
  game.onScore = (p, bull) => {
    points = (bull ? 'Bullseye  ' : '') + '+' + p;
  };
  renderer = await createRangeRenderer(canvas, assets, fail);
  game.cloth = renderer.cloth;
  resize();
  window.range = {
    game,
    tour,
    fps: 0,
    parity: renderer.parity,
    get step() {
      return renderer.step;
    },
  };
  $('loading').hidden = true;
  $('instructions').hidden = false;
  requestAnimationFrame(tick);
}
boot().catch(fail);

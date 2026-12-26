import { createRangeRenderer, loadRange } from './renderer.js';
import { InteractiveRange } from './gameplay.js';
import { createRangePhysics } from './physics.js';
import { RangeTour } from './tour.js';
import { drawEffects } from './effects.js';
import { createMonitor, FramePacer, advanceRange, shutterDegrees, targetHz } from './performance.js';
import { createRangeAudio } from './audio.js';
import { analyticPreset } from './presets.js';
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
  failed = false;
const options = new URLSearchParams(location.search);
const pacer = new FramePacer(options.get('fps') === 'max');
let pending = 0,
  drag = null,
  limited = false,
  points = '',
  status = '',
  statusUntil = -1;
const monitor = createMonitor($('monitor'));
function setUnlocked(enabled) {
  pacer.unlocked = enabled;
  pacer.reset();
  monitor.setUnlocked(enabled);
  $('pace').setAttribute('aria-pressed', String(enabled));
  $('pace').textContent = (enabled ? 'Max FPS' : '30 Hz cap') + ' · 180° shutter';
}
$('pace').onclick = () => setUnlocked(!pacer.unlocked);
setUnlocked(pacer.unlocked);
let refresh = false,
  held = false,
  settle = 0;
const bounceLabels = { full: 'Full color bounce', neutral: 'Neutral bounce', direct: 'Diffuse bounce off' };
function compareBounce() {
  if (!renderer) return;
  const modes = Object.keys(bounceLabels);
  const mode = modes[(modes.indexOf(renderer.bounceMode) + 1) % modes.length];
  renderer.setBounceMode(mode);
  $('bounce').textContent = bounceLabels[mode];
  $('bounce').toggleAttribute('data-control', mode !== 'full');
  if (paused) settle = 40;
  if (active) {
    status = bounceLabels[mode];
    statusUntil = game.clock + 1.4;
  }
}
function holdTour(value) {
  held = value;
  $('hold').textContent = held ? 'Resume tour' : 'Hold tour';
  $('hold').setAttribute('aria-pressed', String(held));
  pacer.reset();
}
$('hold').onclick = () => {
  if (renderer && !active && !paused) holdTour(!held);
};
$('bounce').onclick = compareBounce;
const locked = () => document.pointerLockElement === canvas;
// Until the user chooses, play has sound and the unattended tour is silent.
let soundPreference;
const soundOn = () => soundPreference ?? (active || paused);
const tourSound = document.createElement('button');
$('watch').after(tourSound);
const audio = createRangeAudio((error) => {
  console.warn('Range audio unavailable', error);
  soundPreference = false;
  syncSound();
});
function syncSound() {
  const on = soundOn();
  tourSound.hidden = active || paused;
  tourSound.innerHTML = '<kbd>K</kbd> Sound ' + (on ? 'on' : 'off');
  $('audio').classList.toggle('muted', !on);
  for (const button of [$('audio'), tourSound]) {
    button.setAttribute('aria-label', 'Sound');
    button.setAttribute('aria-pressed', String(on));
    button.setAttribute('aria-keyshortcuts', 'K M');
    button.title = on ? 'Mute sound (K)' : 'Enable sound (K)';
  }
  audio.enable(on && !paused && !document.hidden && !failed);
}
function toggleSound() {
  soundPreference = !soundOn();
  syncSound();
  if (active) {
    status = soundOn() ? 'Sound on' : 'Sound off';
    statusUntil = game.clock + 0.85;
  }
}
$('audio').onclick = tourSound.onclick = toggleSound;
document.addEventListener('visibilitychange', () => {
  pacer.reset();
  syncSound();
  renderer?.restart();
});
syncSound();

// Exposure changes the linear image before the film shoulder. HUD, light
// transport, lamp switches and particle energy stay in their own units.
const brightness = $('brightness');
let exposure = 1;
function setBrightness(value, save = true) {
  brightness.value = String(Number.isFinite(value) ? value : 0);
  const ev = brightness.valueAsNumber;
  const label = (ev > 0 ? '+' : '') + ev.toFixed(1) + ' EV';
  $('ev').value = label;
  brightness.setAttribute('aria-valuetext', label);
  exposure = 2 ** ev;
  if (save) {
    try {
      localStorage.setItem('nept.range.ev', String(ev));
    } catch {
      /* Storage may be disabled. */
    }
  }
  if (!game) return;
  if (paused) refresh = true;
  if (active) {
    status = 'Brightness  ' + label;
    statusUntil = game.clock + 1.2;
  }
}
let initialEV = 0;
try {
  initialEV = Number(localStorage.getItem('nept.range.ev'));
} catch {
  /* Use default exposure. */
}
setBrightness(initialEV, false);
brightness.oninput = () => setBrightness(brightness.valueAsNumber);
$('defaultBrightness').onclick = () => setBrightness(0);

function sound(name, volume, pitch, point) {
  audio.play(name, volume, pitch, point);
  // The slide returns on a loaded chamber and locks back on the last shot.
  if (name === 'gunshot' && game.ammo) audio.play('slide_clack', 0.19, pitch);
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
  if (paused || held) {
    game.update(0, w / h, held ? game.zoom > 0.5 : aim);
    refresh = true;
    hud();
  }
}
function fail(e) {
  failed = true;
  audio.enable(false);
  console.error(e);
  $('loading').hidden = false;
  $('loading').textContent = String(e.message || e);
}
function enter() {
  if (!renderer || active) return;
  if (!paused) reset();
  active = true;
  paused = false;
  held = false;
  settle = 0;
  $('hold').hidden = true;
  syncSound();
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
  pacer.reset();
  syncSound();
  game.shotUntil = -1;
  $('instructions').hidden = false;
  $('start').textContent = 'Resume';
  $('watch').hidden = false;
  $('note').hidden = true;
}
function reset() {
  if (!tour || !renderer) return;
  audio.clear();
  holdTour(false);
  tour.restart();
  pacer.reset();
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
  syncSound();
  $('watch').hidden = true;
  $('hold').hidden = false;
  $('start').textContent = 'Enter range';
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
  if (['Minus', 'Equal', 'Digit0', 'NumpadAdd', 'NumpadSubtract', 'Numpad0'].includes(e.code)) {
    e.preventDefault();
    const up = e.code === 'Equal' || e.code === 'NumpadAdd';
    setBrightness(e.code.endsWith('0') ? 0 : brightness.valueAsNumber + (up ? 0.1 : -0.1));
    return;
  }
  if (
    e.target === brightness &&
    [
      'ArrowLeft',
      'ArrowRight',
      'ArrowUp',
      'ArrowDown',
      'Home',
      'End',
      'PageUp',
      'PageDown',
      'Space',
      'Enter',
    ].includes(e.code)
  )
    return;
  if (e.repeat) return;
  if (e.code === 'KeyX' || e.code === 'F5') {
    e.preventDefault();
    reset();
    return;
  }
  if (e.code === 'KeyU') {
    setUnlocked(!pacer.unlocked);
    return;
  }
  if (e.code === 'KeyB') {
    compareBounce();
    return;
  }
  if (e.code === 'KeyI' && !active && !paused) {
    holdTour(!held);
    return;
  }
  if (e.code === 'KeyH') $('monitor').hidden = !$('monitor').hidden;
  if (e.code === 'KeyL' && !paused) {
    game.flashlight = !game.flashlight;
    if (held) game.frame[76] = Number(game.flashlight);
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
function present() {
  game.frame[71] = exposure;
  renderer.draw(game.frame, game.transforms, 0, game);
}
function tick(now) {
  if (failed) return;
  requestAnimationFrame(tick);
  if (pending >= 2 || document.hidden) return;
  if (paused) {
    monitor(now, false);
    if ((refresh || settle > 0) && pacer.take(now) !== null) {
      present();
      refresh = false;
      if (settle > 0) settle--;
      pending++;
      renderer.device.queue.onSubmittedWorkDone().then(() => pending--);
    }
    return;
  }
  const dt = pacer.take(now);
  if (dt === null) return;
  const lap = tour.laps;
  const step = Math.floor(game.walk / Math.PI);
  if (!held || (!renderer.step && !tour.time))
    advanceRange(game, active ? null : tour, dt, canvas.width / canvas.height, keys, aim);
  if (!active) {
    if (lap !== tour.laps) {
      audio.clear();
      renderer.restart();
    } else if (step !== Math.floor(game.walk / Math.PI)) {
      audio.play('footstep', 0.1, step % 2 ? 0.96 : 1.03);
    }
  }
  audio.listen(game);
  present();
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
  const seed = options.get('seed');
  tour = new RangeTour(game, seed === null ? undefined : Number(seed) >>> 0);
  game.onScore = (p, bull) => {
    points = (bull ? 'Bullseye  ' : '') + '+' + p;
  };
  const analytic = options.get('preset') === 'analytic';
  if (analytic) Object.assign(assets, analyticPreset());
  $('preset').textContent = analytic ? 'Analytic' : 'NePT';
  assets.pacer = pacer;
  if (options.get('traversal') === 'original') assets.traversal = 'original';
  renderer = await createRangeRenderer(canvas, assets, fail);
  game.cloth = renderer.cloth;
  game.cloth.track((pose) => game.updateBannerCollision(pose));
  resize();
  window.range = {
    game,
    tour,
    fps: 0,
    get targetHz() {
      return pacer.unlocked ? null : targetHz;
    },
    preset: analytic ? 'analytic' : 'learned',
    shutterDegrees,
    traversal: renderer.schedule.traversal,
    parity: renderer.parity,
    get bounceMode() {
      return renderer.bounceMode;
    },
    get held() {
      return held;
    },
    get step() {
      return renderer.step;
    },
  };
  $('loading').hidden = true;
  $('instructions').hidden = false;
  requestAnimationFrame(tick);
}
boot().catch(fail);

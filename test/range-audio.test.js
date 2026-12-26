import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, readdirSync } from 'node:fs';
import { createRangeAudio } from '../src/range/audio.js';

const root = new URL('../public/range/', import.meta.url);
const files = readdirSync(root)
  .filter((name) => name.endsWith('.wav'))
  .sort();
const point = { x: 3, y: 0.5, z: 8 };

function node(...params) {
  return {
    ...Object.fromEntries(params.map((key) => [key, { value: 0 }])),
    connect(to) {
      return (this.output = to);
    },
    disconnect() {
      this.output = null;
    },
  };
}

// Exercise the Web Audio graph without an audio device or a network server.
function setup(t) {
  const urls = [],
    sources = [];
  const position = ['positionX', 'positionY', 'positionZ'];
  const listener = node(...position, 'forwardX', 'forwardY', 'forwardZ');
  const context = {
    listener,
    destination: node(),
    resume: t.mock.fn(async () => {}),
    suspend: t.mock.fn(async () => {}),
    decodeAudioData: async (name) => ({ name }),
    createGain: () => node('gain'),
    createPanner: () => node(...position),
    createDynamicsCompressor: () => node('attack', 'release', 'threshold', 'knee', 'ratio'),
    createBufferSource() {
      const source = {
        ...node('playbackRate'),
        start() {
          this.started = true;
        },
        stop() {
          this.stopped = true;
        },
      };
      sources.push(source);
      return source;
    },
  };
  const original = globalThis.AudioContext;
  globalThis.AudioContext = class {
    constructor() {
      return context;
    }
  };
  t.after(() => {
    if (original) globalThis.AudioContext = original;
    else delete globalThis.AudioContext;
  });
  t.mock.method(globalThis, 'fetch', async (url) => {
    urls.push(url);
    return { ok: true, arrayBuffer: async () => url };
  });
  const audio = createRangeAudio(assert.fail);
  return { audio, context, urls, sources };
}

test('the silent tour loads nothing until opt-in, then decodes the exact NEON-3D bank once', async (t) => {
  const { audio, urls, sources, context } = setup(t);
  await audio.play('gunshot', 0.46);
  assert.equal(urls.length, 0);
  assert.equal(sources.length, 0);
  audio.enable(true);
  audio.enable(false);
  audio.enable(true);
  assert.equal(context.resume.mock.callCount(), 2);
  assert.equal(context.suspend.mock.callCount(), 1);
  assert.deepEqual(
    urls.sort(),
    files.map((file) => './range/' + file),
  );
  // SHA-256 of sorted filename + raw bytes from neon-3d c0d2f6b, excluding music.
  const digest = createHash('sha256');
  for (const file of files) digest.update(file).update(readFileSync(new URL(file, root)));
  assert.equal(digest.digest('hex'), 'fd32b518de0c2e312f79cb8058d7fcec6cf03c312437b57a475cc83ea8bab240');
});

test('local shots overlap while impacts retain their world position and track the listener', async (t) => {
  const { audio, sources, context } = setup(t);
  audio.enable(true);
  await audio.play('gunshot', 0.46, 0.98);
  await audio.play('gunshot', 0.46, 1.02);
  const impact = { ...point };
  const pending = audio.play('hit_cloth', 0.31, 1, impact);
  impact.z = 50;
  await pending;
  const [a, b, c] = sources;
  assert.ok(a.started && !a.stopped && b.started && c.started);
  assert.equal(a.buffer, b.buffer);
  assert.equal(a.playbackRate.value, 0.98);
  assert.equal(b.playbackRate.value, 1.02);
  const mix = a.output.output;
  assert.ok(mix.threshold.value < 0 && mix.ratio.value > 1 && mix.output.gain.value < 1);
  const panner = c.output.output;
  assert.equal(panner.output, mix);
  assert.equal(panner.positionX.value, 3);
  assert.equal(panner.positionZ.value, -8);
  assert.ok(panner.refDistance > 0 && panner.rolloffFactor > 0);
  audio.listen({ eye: point, forward: { x: 0, y: 0, z: 1 } });
  assert.equal(context.listener.positionZ.value, -8);
  assert.equal(context.listener.forwardZ.value, -1);
  b.onended();
  assert.equal(b.output, null);
  audio.clear();
  assert.ok(a.stopped && c.stopped && !b.stopped);
  assert.equal(panner.output, null);
});

test('pause and reset cancel pending decodes across immediate resume and replay', async (t) => {
  const { audio, sources } = setup(t);
  audio.enable(true);
  const beforePause = audio.play('explosion', 0.75, 1, point);
  audio.enable(false);
  await audio.play('footstep', 0.2);
  audio.enable(true);
  const beforeReset = audio.play('slide_clack', 0.2);
  audio.clear();
  await Promise.all([beforePause, beforeReset, audio.play('footstep', 0.17)]);
  assert.equal(sources.length, 3);
  assert.deepEqual(
    sources.map((s) => !!s.started),
    [false, false, true],
  );
  audio.enable(false);
  assert.ok(sources[2].stopped);
});

test('debris and repeated impacts stay bounded and leave room for the weapon', async (t) => {
  const { audio, sources } = setup(t);
  audio.enable(true);
  for (const name of ['shell_ping', 'glass_break', 'chain', 'hit_card', 'hit_wood']) {
    for (let i = 0; i < 40; i++) await audio.play(name, 0.45, 1, point);
  }
  assert.equal(sources.length, 20);
  for (const name of ['gunshot', 'slide_clack', 'reload_mag_in', 'footstep', 'land_thud']) {
    await audio.play(name, 0.5);
  }
  assert.equal(sources.length, 24);
  assert.ok(sources[20].started);
  audio.clear();
  for (let i = 0; i < 12; i++) await audio.play('gunshot', 0.46);
  assert.equal(sources.filter((s) => s.started && !s.stopped).length, 5);
  assert.ok(!sources.at(-1).stopped);
});

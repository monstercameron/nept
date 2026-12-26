// Per-clip trims for the mono NEON-3D bank. The bright plate and blast have
// particularly loud attacks. Keep the quieter material hits distinct.
const trims = {
  gunshot: 1,
  slide_clack: 1,
  footstep: 0.8,
  land_thud: 1,
  dry_fire: 1,
  reload_mag_out: 1,
  reload_mag_in: 1,
  reload_rack: 1,
  shell_ping: 0.75,
  hit_cloth: 1.25,
  hit_card: 1.15,
  hit_can: 1,
  hit_concrete: 1,
  hit_steel: 1.15,
  hit_wood: 1,
  steel_ding: 0.6,
  gong: 0.9,
  glass_break: 1,
  pot_break: 1,
  chain: 0.85,
  gas_jet: 0.65,
  explosion: 0.75,
};

async function decode(context, name) {
  try {
    const file = await fetch('./range/' + name + '.wav');
    if (!file.ok) throw Error(String(file.status));
    return await context.decodeAudioData(await file.arrayBuffer());
  } catch (error) {
    console.warn('Range sound unavailable', name, error);
    return null;
  }
}

// The range looks along +Z. Reflect Z into Web Audio's right-handed space.
function position(node, point) {
  if (!node.positionX) return node.setPosition(point.x, point.y, -point.z);
  node.positionX.value = point.x;
  node.positionY.value = point.y;
  node.positionZ.value = -point.z;
}

export function createRangeAudio(onUnavailable) {
  let context,
    mix,
    enabled = false;
  const clips = new Map();
  const voices = new Set();

  function open() {
    context = new AudioContext({ latencyHint: 'interactive' });
    mix = context.createDynamicsCompressor();
    mix.threshold.value = -10;
    mix.knee.value = 6;
    mix.ratio.value = 8;
    mix.attack.value = 0.003;
    mix.release.value = 0.15;
    const master = context.createGain();
    master.gain.value = 0.7;
    mix.connect(master).connect(context.destination);
    for (const name of Object.keys(trims)) clips.set(name, decode(context, name));
  }

  function release(voice) {
    voices.delete(voice);
    voice.source.onended = null;
    voice.source.disconnect();
    voice.gain.disconnect();
    voice.panner?.disconnect();
  }

  function stop(voice) {
    if (voice.source.buffer) voice.source.stop();
    release(voice);
  }

  function clear() {
    for (const voice of voices) stop(voice);
  }

  function enable(on) {
    if (on === enabled) return;
    enabled = on;
    if (!on) {
      clear();
      context?.suspend().catch(() => {});
      return;
    }
    // Create and resume synchronously inside the button/key gesture.
    try {
      if (!context) open();
      context.resume().catch(onUnavailable);
    } catch (error) {
      onUnavailable(error);
    }
  }

  function listen({ eye, forward }) {
    if (!voices.size) return;
    const listener = context.listener;
    position(listener, eye);
    if (!listener.forwardX) return listener.setOrientation(forward.x, forward.y, -forward.z, 0, 1, 0);
    listener.forwardX.value = forward.x;
    listener.forwardY.value = forward.y;
    listener.forwardZ.value = -forward.z;
  }

  async function play(name, volume, pitch = 1, point) {
    if (!enabled || !clips.has(name) || volume <= 0) return;
    // Reserve four voices for local cues during bursts of debris. Recycle
    // the oldest tail of the same clip during sustained rapid fire.
    let oldest,
      count = 0;
    for (const voice of voices) {
      if (voice.name !== name) continue;
      oldest ??= voice;
      count++;
    }
    if (point && (voices.size >= 20 || count >= 5)) return;
    if (count >= 5) stop(oldest);
    if (voices.size >= 24) return;

    const start = performance.now();
    const source = context.createBufferSource();
    const gain = context.createGain();
    source.playbackRate.value = Math.max(0.5, Math.min(pitch, 2));
    // Several objects can shatter on the same tick with identical waveforms.
    gain.gain.value = Math.min(1, volume * trims[name]) / (point ? Math.sqrt(1 + count) : 1);
    source.connect(gain);
    const voice = { name, source, gain };
    if (point) {
      const panner = (voice.panner = context.createPanner());
      panner.panningModel = 'equalpower';
      panner.refDistance = 3;
      panner.rolloffFactor = 0.28;
      position(panner, point);
      gain.connect(panner).connect(mix);
    } else gain.connect(mix);
    voices.add(voice);
    const buffer = await clips.get(name);
    // Reset, pause and mute also cancel voices waiting for their first decode.
    if (!voices.has(voice)) return;
    if (!buffer || performance.now() - start > 200) return release(voice);
    source.buffer = buffer;
    source.onended = () => release(voice);
    source.start();
  }

  return { enable, clear, listen, play };
}

// Shared inputs for the lighting probe and the matching screen replay.
import { createHash } from 'node:crypto';

export function transportSettings(env = process.env) {
  const scene = env.TRANSPORT_SCENE ?? 'base';
  const off = Number(env.TRANSPORT_OFF ?? 0);
  if (!['base', 'range'].includes(scene) || !Number.isInteger(off) || off < 0 || off > 4095)
    throw Error('Expected base or range, and a 12-bit mask of disabled strips');
  return { scene, off };
}

export function fingerprint(mesh) {
  return createHash('sha256').update(new Uint8Array(mesh)).digest('hex');
}

export function requireMatchingField(metadata, config, path, mode) {
  if (
    (metadata.field ?? 'camera') !== 'camera' ||
    (metadata.primary ?? 'live') !== 'live' ||
    metadata.mode !== mode ||
    metadata.path !== path ||
    (metadata.scene ?? 'base') !== config.scene ||
    (metadata.off ?? 0) !== config.off ||
    (metadata.meshHash && metadata.meshHash !== config.meshHash)
  )
    throw Error('Incompatible lighting cache for ' + path);
  const visits = mode === 'dense' ? metadata.saved.at(-1) : metadata.repeats;
  if (!Number.isInteger(visits) || visits <= (metadata.burnIn ?? 24))
    throw Error('Incomplete lighting cache for ' + path);
}

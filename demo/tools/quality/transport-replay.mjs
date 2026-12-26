// Replace only the native reference's surface-cache dispatches with the
// independently integrated lighting for that camera and animation pose.
import { readFileSync } from 'node:fs';
import { requireMatchingField } from './transport-settings.mjs';
import { pathToFileURL } from 'node:url';

export async function transportReplay(source) {
  return (await import(pathToFileURL(source))).createRangeRenderer;
}
export function fieldLoader(name, config) {
  const dir = '.research/range-quality/' + (process.env.FIELD_PREFIX ?? 'irr') + '-' + name + '-truth/';
  const metadata = JSON.parse(readFileSync(dir + 'transport.json'));
  requireMatchingField(metadata, config, name, 'dense-motion');
  return (i) => {
    if (!metadata.saved.includes(i)) throw Error('Missing dense lighting for ' + name + ' at ' + i);
    return readFileSync(dir + i + '.f32');
  };
}

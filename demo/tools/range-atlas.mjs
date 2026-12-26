// Expand the split NEON-3D virtual texture. Each 4x4 block has independent
// endpoint pairs and omits the index field for constant channels.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
const root = new URL('../../../neon-3d/assets/', import.meta.url);
const parts = ['pistol_range.n3vt', 'pistol_range.n3vt.2'].map((n) => readFileSync(new URL(n, root)));
const words = new Uint32Array(parts[0].buffer, parts[0].byteOffset, 2692);
if (words[1] !== 2 || words[3] !== 1344) throw Error('Unexpected N3VT header');
const size = Number(process.argv[2] ?? 4096);
if (![4096, 8192].includes(size)) throw Error('Expected 4096 or 8192');
const stride = 9,
  pixels = new Uint8Array(size * size * stride);
const order = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];
function tile(index, x, y, scale) {
  const offset = words[4 + index * 2],
    len = words[5 + index * 2];
  if (!len) return;
  const data = parts[offset >>> 31];
  let cursor = offset & 0x7fffffff;
  for (let b = 0; b < 4096; b++) {
    const ax = x + (b % 64) * 4 * scale,
      ay = y + (b >>> 6) * 4 * scale;
    for (let k = 0; k < 5; k++) {
      const channels = k < 2 ? 3 : 1,
        bits = k === 2 || k === 3 ? 3 : 2;
      const start = cursor;
      cursor += 2 * channels;
      let diff = false;
      for (let j = 0; j < channels; j++) diff ||= data[start + j] !== data[start + channels + j];
      const indices = cursor;
      if (diff) cursor += bits * 2;
      for (let i = 0; i < 16; i++) {
        const shift = i * bits,
          idx = indices + (shift >>> 3);
        const f = diff
          ? (((data[idx] | (data[idx + 1] << 8)) >>> (shift & 7)) & ((1 << bits) - 1)) / ((1 << bits) - 1)
          : 0;
        const u = order[i] % 4,
          v = order[i] >>> 2;
        for (let j = 0; j < channels; j++) {
          const val = Math.round(data[start + j] * (1 - f) + data[start + channels + j] * f);
          const channel = k < 2 ? k * 3 + j : 4 + k;
          for (let a = 0; a < scale; a++)
            for (let d = 0; d < scale; d++)
              pixels[((ay + v * scale + a) * size + ax + u * scale + d) * stride + channel] = val;
        }
      }
    }
  }
  if (cursor !== (offset & 0x7fffffff) + len) throw Error('Bad tile ' + index);
}
const ratio = size / 4096;
for (let i = 0; i < 64; i++) tile(1280 + i, (i % 8) * 512 * ratio, (i >> 3) * 512 * ratio, 2 * ratio);
for (let i = 0; i < 256; i++) tile(1024 + i, (i % 16) * 256 * ratio, (i >> 4) * 256 * ratio, ratio);
if (size === 8192) for (let i = 0; i < 1024; i++) tile(i, (i % 32) * 256, (i >> 5) * 256, 1);
mkdirSync(new URL('../.research/', import.meta.url), { recursive: true });
writeFileSync(new URL('../.research/.nept-atlas-' + size, import.meta.url), pixels);

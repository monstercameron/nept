// Resolve URLs exactly as a static server mounted at /nept/ would.
// Compare against a case-sensitive file set even on Windows.
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const directory = 'dist/pages';
const base = new URL('https://local.invalid/nept/');
const files = new Set(readdirSync(directory, { recursive: true }).map((p) => p.replaceAll('\\', '/')));
const read = (name) => readFileSync(join(directory, name), 'utf8');
const missing = new Set();
const pages = ['index.html', 'research/index.html', 'demo/index.html'];
function check(path, from) {
  const url = new URL(path, new URL(from, base));
  if (url.protocol === 'data:' || url.protocol === 'mailto:') return;
  if (url.origin !== base.origin) {
    if (url.protocol !== 'https:') missing.add(from + ' uses insecure URL ' + path);
    return;
  }
  if (!url.pathname.startsWith(base.pathname)) {
    missing.add(from + ' escapes /nept/ via ' + path);
    return;
  }
  let file = decodeURIComponent(url.pathname.slice(base.pathname.length));
  if (!file || file.endsWith('/')) file += 'index.html';
  if (!files.has(file)) missing.add(from + ' links to missing ' + file);
  else if (
    url.hash &&
    file.endsWith('.html') &&
    !read(file).includes('id="' + decodeURIComponent(url.hash.slice(1)) + '"')
  ) {
    missing.add(from + ' links to missing ' + file + url.hash);
  }
}
for (const name of pages) {
  const html = read(name);
  for (const [, path] of html.matchAll(/\s(?:href|src)="([^"]+)"/g)) check(path, name);
}
for (const [, path] of read('site/site.css').matchAll(/url\(["']?([^)'"]+)/g)) check(path, 'site/site.css');
for (const key of ['?range', '?lab']) {
  if (!read('index.html').includes('demo/' + key)) missing.add('Missing demo link ' + key);
}
for (const key of ['method', 'experiments', 'webgpu', 'limits', 'reproduce'])
  check('research/#' + key, 'index.html');
for (const f of readdirSync('public', { recursive: true }))
  check('./' + f.replaceAll('\\', '/'), 'demo/index.html');
for (const name of [
  'src/checks.js',
  'src/gpu.js',
  'src/main.js',
  'src/scenes.js',
  'src/range/main.js',
  'src/range/renderer.js',
  'src/range/range.html',
]) {
  if (/['"]\/(?:models\/|range\/|stability\.json|\?)/.test(readFileSync(name, 'utf8')))
    missing.add(name + ' uses a root-relative URL');
}
for (const { uri } of JSON.parse(read('demo/models/Sponza.gltf')).buffers)
  check(uri, 'demo/models/Sponza.gltf');
if (missing.size) throw Error([...missing].join('\n'));
console.log('Verified local Pages links, anchors and demo assets under /nept/.');

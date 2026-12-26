import { execFileSync } from 'node:child_process';
import { cpSync, mkdirSync, rmSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { build } from 'vite';

// The preview server and Pages workflow both serve only this generated tree.
const out = 'dist/pages';
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
execFileSync('go', ['run', '.', '-out', '../' + out], { cwd: 'site', stdio: 'inherit' });
cpSync('LICENSE', out + '/LICENSE.txt');
writeFileSync(
  out + '/THIRD_PARTY.md',
  readFileSync('THIRD_PARTY.md', 'utf8')
    .replaceAll('](demo/public/', '](demo/')
    .replace('](site/static/', '](site/'),
);
await build({ root: 'demo', build: { outDir: resolve(out, 'demo'), emptyOutDir: true } });
await import('./check-pages.mjs');

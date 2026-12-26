import { execFileSync } from 'node:child_process';
import { cpSync, mkdirSync, rmSync, readFileSync, writeFileSync } from 'node:fs';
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
    .replaceAll('](public/', '](demo/')
    .replace('](site/static/', '](site/'),
);
await build({ build: { outDir: out + '/demo' } });
await import('./check-pages.mjs');

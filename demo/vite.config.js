import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  plugins: [
    {
      name: 'nept-runtime-notices',
      async generateBundle() {
        const { readFile } = await import('node:fs/promises');
        for (const pkg of ['three', 'jolt-physics']) {
          this.emitFile({
            type: 'asset',
            fileName: 'licenses/' + pkg + '.txt',
            source: await readFile(new URL('../node_modules/' + pkg + '/LICENSE', import.meta.url), 'utf8'),
          });
        }
      },
    },
  ],
  server: {
    watch: { ignored: ['**/.research/**', '**/research/**', '**/dist/**'] },
    fs: { deny: ['.env', '.env.*', '*.{crt,pem}', '**/.git/**', '**/.research/**'] },
  },
});

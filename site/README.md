# Publishing NePT

The [live site](https://monstercameron.github.io/nept/) includes the [final report](https://monstercameron.github.io/nept/thesis/), [methods article](https://monstercameron.github.io/nept/research/) and [WebGPU demo](https://monstercameron.github.io/nept/demo/?range). GoWebFrameWerks and GoWebFrameWidgets render the HTML. The report uses the models and measurements from [demo](../demo/) and the archived [CUDA results](../research/runs/).

The final report comes from [one Markdown source](../research/THESIS.md). [thesis.go](thesis.go) renders tables with Goldmark, verifies cited repository paths, copies the PNG and JSON evidence into the publication and appends the shared bibliography. Browser print styles support saving the report as a PDF.

## Local preview

Use Node.js 24 or newer and Go 1.25 or newer. From the repository root run

```sh
npm ci
npm run dev:pages
```

Visit [the local preview](http://localhost:4178/nept/). This command builds once. After an edit, run `npm run pages` and refresh the browser.

## Build and deployment

[build.mjs](build.mjs) generates the publication, copies license notices and bundles the demo under `dist/pages/demo/`. [check-pages.mjs](check-pages.mjs) checks links and assets using the same case-sensitive paths and project prefix as GitHub Pages. Keep generated files out of Git.

In repository **Settings → Pages**, set the build source to **GitHub Actions**. The [workflow](../.github/workflows/pages.yml) validates pull requests. A push or manual workflow run on `main` uploads the verified `dist/pages/` tree and deploys it through the `github-pages` environment. Only the deploy job can write Pages.

# NePT

NePT experiments with estimating light between ray-traced measurements. This repository contains the [Python and CUDA research](research/README.md), the [WebGPU renderer](demo/), a playable shoothouse, a six-scene lab and a [static research site](site/).

[Live site](https://monstercameron.github.io/nept/) · [Final report](https://monstercameron.github.io/nept/thesis/) · [Methods](https://monstercameron.github.io/nept/research/) · [Play Range 20](https://monstercameron.github.io/nept/demo/?range&fps=max) · [Play without inference](https://monstercameron.github.io/nept/demo/?range&fps=max&preset=analytic) · [Open the lab](https://monstercameron.github.io/nept/demo/?lab)

![A red cylinder and its shadow in the rail flashlight beam as a shot lights the crate and wall](demo/results/quality/tour/weapon-light.jpg)

[Full report and evidence index](research/THESIS.md) · [Light transport and side-by-side results](research/TRANSPORT.md)

## Repository layout

| Directory | Contents |
| --- | --- |
| [demo/](demo/) | WebGPU renderer, WGSL shaders, playable range, lab, assets, tests and recorded measurements |
| [research/](research/) | Python and CUDA experiments, model checkpoints, archived runs and research log |
| [site/](site/) | GoWebFrameWerks and GoWebFrameWidgets publication, citations and Pages build scripts |

## Run locally

Install Node.js 24 or newer. The research site also needs Go 1.25 or newer.

```sh
npm ci
npm run dev:pages
```

Open the [homepage](http://localhost:4178/nept/), [technical report](http://localhost:4178/nept/research/), [shoothouse](http://localhost:4178/nept/demo/?range) or [lab](http://localhost:4178/nept/demo/?lab). The report includes a working network example, matched image comparisons, [prior work](http://localhost:4178/nept/research/#prior-work) and 18 downloadable [BibTeX records](http://localhost:4178/nept/research/references.bib). GoWebFrameWerks and GoWebFrameWidgets generate the site. The report and still images work without WebGPU.

For the demo alone, run `npm run dev` or double-click **Launch NePT WebGPU.cmd** on Windows. Use a WebGPU-capable browser with hardware acceleration on localhost or HTTPS. The app has no WebGL fallback. The [gameplay guide](demo/GAMEPLAY.md) covers controls and differences from the NEON-3D range.

## Range 20 release

The main link runs the full learned renderer at display speed. The analytic link uses the fastest configuration in the [paired native comparison](research/RANGE_FPS.md). Both keep the full ray budget and moving-shadow fix. Press **U** for 30 Hz. The best pair reached **99.64 FPS learned and 102.20 FPS analytic** on one GPU, excluding shared physics and presentation. The learned version had a shorter 95th-percentile GPU frame in both analytic comparisons. Neither mode leads on every measure.

## What the networks contribute

Four small networks with **1,151 parameters** estimate lighting changes, blend reflections, filter shadows and stabilize the image. A separate [NeDO](https://arxiv.org/abs/2612.31513v2) model by Zhou and colleagues drives cloth. The first CUDA solver and its training objective differ from the models shipped in WGSL.

- In two 384 × 384 CUDA room tests, NePT completed full still renders in about half the time of a 2,048-path-per-pixel tracer at slightly lower measured error. The timing includes construction of light links. [Experiment 003](research/runs/2026-12-25-003/resolution/) compares complete algorithms at different sampling budgets.
- In [four earlier shoothouse clips](demo/results/quality/tour/ablation.json), replacing simple fixed rules with the learned models cut RGB error by 14.1%. The advantage over a motion-aware hand-written filter was 0.6%. The dense reference shares NePT’s lighting approximations.
- In those earlier tests at equal ray budgets both [fixed](demo/results/quality/tour/paired-fixed.json) and [motion-aware](demo/results/quality/tour/paired-analytic.json) controls rendered slightly faster. Absolute throughput varied greatly. These native runs on one GPU do not establish sustained 60 FPS in a browser.

See the [CUDA research log](research/DEVLOG.md), [WebGPU log](demo/DEVLOG.md), [measurement guide](demo/tools/quality/README.md) and [citation records](site/citations.go) for details.

## Build and check

| Command | Result |
| --- | --- |
| `npm test` | CPU checks, model parity examples and scripted gameplay |
| `npm run build` | Standalone demo in `dist/demo` |
| `npm run pages` | Generates `dist/pages` with a fresh demo and checks links under `/nept/` |
| `npm run preview:pages` | Serves the generated site locally |
| `go test ./...` inside `site` | Checks navigation, bibliography, assets and model counts |
| `python research/verify_runs.py` | Checks archived source against the original experiment manifests |

The [Pages workflow](.github/workflows/pages.yml) checks pull requests and publishes successful builds of `main` to [GitHub Pages](https://monstercameron.github.io/nept/). Only the generated `dist/pages` directory is deployed. See the [publishing guide](site/README.md) for details.

See the [demo guide](demo/README.md) for controls, renderer modes, profiling, and asset generation.

## License and credits

Original NePT work is [MIT licensed](LICENSE). Read [third-party notices](THIRD_PARTY.md) and [range credits](demo/public/range/ASSETS_LICENSES.md) before reuse. The Stanford Dragon, Crytek Sponza, OpenFPS viewmodel, audio, NeDO weights, runtime dependencies and font retain their upstream terms.

# Photon relaxation for moving caustics

**Status, 2026-12-26: UNTESTED.** Plan and code only. Nothing here has been compiled or run, and there are no results.

**Question.** Photon relaxation moves photons apart so that a small kernel gives a smooth image. It normally takes many iterations. Can one small learned step, shared by all photons, replace those iterations for thin moving caustics without shifting or blurring them?

A network is only worth training if relaxation itself pays off. This study therefore starts with a gate: does relaxation, tuned and without a network, beat not moving the photons at equal time?

This is separate from the [path-finding study](../manifold/README.md). No paths are solved here.

## What is already known

| Work | What it does | Consequence here |
|---|---|---|
| [Into the Blue](https://markwjones.github.io/publications/2009_Photon_Relaxation.html), Spencer and Jones 2009 | Repels each photon from its nearest neighbours, typically 20 iterations. Limits movement at detected edges and damps long steps. | Main deterministic baseline. |
| [Progressive Photon Relaxation](https://doi.org/10.1145/2421636.2421643), Spencer and Jones 2013 | Keeps a persistent photon set and uses later photon passes to estimate each cell's flux. Describes photons escaping across flux boundaries. With a fixed neighbour count, the bias does not vanish. | Moving photons is biased. Not reproduced: it needs many more photons per image than a moving-light frame allows. |
| [Photon Parameterisation](https://doi.org/10.1111/cgf.12028), Spencer and Jones 2013 | Shows that plain relaxation blurs overlapping filaments. Separates ray envelopes and limits movement with local principal components. Names temporally coherent relaxation as future work. | Crossing folds are a required test. Source of the `pca` guard. |
| [Photon Differential Splatting](https://doi.org/10.1111/cgf.12347), Frisvad et al. 2014 | Splats each photon with its own stretched footprint. | Strongest control without motion. Needs no neighbour search. |
| [Photon differentials in space and time](https://erleben.github.io/pubs/2010/schoeth.ea10/schoeth.ea10.pdf), Schjøth et al. | Extends the footprints to motion blur. | Prior work on animated caustics. Motion blur is not tested here. |
| [Deep Photon Mapping](https://arxiv.org/abs/2004.12069), Zhu et al. 2020 | A network predicts kernel weights from nearby photons. | Learned density estimation is prior work. |
| [Neural Progressive Photon Mapping](https://doi.org/10.1111/cgf.70408), Benoist et al. 2026 | A network predicts the shape and size of a simple kernel. Reports state-of-the-art caustics at equal time. | Closest learned alternative. It changes the kernel, not the photon positions. Not reproduced, so nothing here can claim to beat it. |
| [Lennard-Jones Layer](https://arxiv.org/abs/2402.03287), Na et al. 2024 | Uses particle forces to even out point clouds inside learned pipelines. | Using such updates with networks is prior work. |

We found no paper on a learned photon displacement for moving caustics. The search was short, so this is not a claim of novelty.

## Where relaxation can go wrong

1. **It moves flux.** Total flux stays the same, but light ends up in the wrong place. Total flux is therefore a check on the code, and flux error in 8x8 pixel blocks is the real measure.
2. **It widens folds.** Brightness jumps at a fold. Repulsion pushes photons from the bright side to the dark side, which blurs the edge and shifts the peak.
3. **It mixes crossing sheets.** Repulsion between two overlapping sheets flattens both.
4. **It erases real structure.** An even spacing is only correct where the light is even. More iterations can look smoother and be more wrong.
5. **It crosses surfaces.** Neighbours on another surface must not interact, and photons must not leave their surface.
6. **It lags or drifts.** Carrying displacements from frame to frame can accumulate error away from the traced landing point.
7. **Its kernel depends on the photons.** The estimate is biased even when the photons are not moved.

## Experiment

**Photons.** Vertical parallel light refracts by Snell's law at a moving water surface and lands on a floor. The surface is a sum of travelling waves, so landing points and their derivatives are exact. All photons carry equal flux. Fresnel loss, absorption and repeated refraction are left out. This is a physically derived test, not a full renderer.

| Scene | Use | Purpose |
|---|---|---|
| `waves` | tuning, and new seeds for the test | Moving folds |
| `cross` | test only | Two wave trains whose thin folds cross |
| `fast` | test only | Four times the motion per frame |
| `step` | test only | Raised half floor, giving a hard surface boundary and a shadow |
| `rough` | test only | Small random deflections, a surrogate for a rough surface. Photon footprints miss this blur. |
| `deep` | test only | Stronger focusing with more overlapping sheets |

**Reference.** 6.6 million photons per frame on a regular grid, binned into pixels. A second grid with another offset measures the reference error.

**Arms**

| Arm | Photons move? | Description |
|---|---|---|
| `fixed` | no | One kernel radius for the image |
| `knn` | no | Radius from the 12th nearest photon |
| `diff` | no | Stretched footprint from the photon's derivatives |
| `relax_free` | yes | Plain repulsion |
| `relax_pca` | yes | Repulsion with 2009-style damping and a simplified principal-component guard |
| `relax_cap` | yes | Repulsion only within one ray sheet, with displacement limited to a multiple of the photon's own footprint |
| `warm_pca`, `warm_cap` | yes | One or two iterations, starting from last frame's displacement |

- Every arm may use temporal image blending. Its parameters are tuned by the same procedure.
- Photons come either from a fixed low-discrepancy pattern or from fresh random numbers each frame. The fixed pattern is a strong control, because it already removes much of the noise and flicker.
- The guards are our simplified versions, not reimplementations of the papers. All photons move at once per iteration, while the 2009 method moves them one after another.

**Equal time.** All code is single-threaded C++. Time includes tracing, derivatives, grid building, every neighbour search, relaxation and splatting. Each arm gets as many photons as fit in the budget. Budgets are 4 ms and 16 ms. Tracing here is much cheaper than in a real scene, so the 16 ms budget is repeated with the trace time multiplied by 10. That case is a cost model, not a measurement.

**Measures**

- Image error: SMAPE and RMSE divided by the mean. Tuning minimises their geometric mean.
- Sharpness: how strongly the reference's brightness slope across each fold appears in the image. 1 is equal and lower is blurred.
- Peak location: absolute and signed offset across the fold, in pixels.
- Time: error in the frame-to-frame change, and signed offset over 60 frames.
- Flux: total, and in 8x8 pixel blocks.

## Rules fixed before any run

1. Parameters are tuned only on `waves` with tuning seeds. All other scenes and seeds are held out.
2. The comparison arm is the best one without photon motion, chosen on the tuning scenes.
3. **Relaxation pays off** in a time setting if a `relax` or `warm` arm, also chosen on the tuning scenes, lowers both image errors by at least 5% on held-out scenes. The 95% interval over sequences must exclude zero for both.
4. It must also not worsen the absolute peak offset by more than 0.1 pixel, the block flux error by more than 5% or the sharpness by more than 0.05.
5. **Gate for learning.** Each `relax` arm is also tuned while being charged for only one iteration. This `ideal` variant stands for a network that is free to run and reproduces the whole relaxation in one step. A network is trained only if `ideal` passes rules 3 and 4 in at least one time setting.
6. If the gate fails, no network is trained and the result is reported as negative. `ideal` bounds networks that imitate this relaxation. A network trained directly on image error could in principle do better, so a failed gate does not rule that out.

## Learned step, only if the gate opens

One residual step on top of one guarded classical step. A network of about 1,000 weights, shared by all photons, reads the neighbour offsets divided by the local radius, the photon's footprint and last frame's displacement. It outputs a displacement in the footprint's axes. The same cap and surface limits apply, so it cannot carry flux across a boundary.

It is trained on image error against the reference on new wave surfaces. Controls are the same step with the network set to zero, the best tuned relaxation and the best arm without motion. It counts as useful only if it beats all three by rules 3 and 4, with its own cost included.

## Limits known in advance

- One light, one refraction, flat floors and one processor thread. GPU cost ratios can differ.
- `diff` and `relax_cap` need ray derivatives, which are easy here and harder in a real scene.
- The smallest kernel radius is one pixel, so features thinner than that are blurred in every arm.

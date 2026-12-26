# Learned updates for specular light paths

**Status, 2026-12-26.** The learned warm start and the learned curvature-aware step are slower than tuned Newton on every scene. For moving lights, reusing last frame's paths helps a lot and the network adds nothing. A residual-only optimizer in the style of NeDO converges from poor starts far more often than Newton on most scenes. With a Newton finish it is still 1.7 to 7.7 times slower than tuned Newton on the three scenes timed.

**Question.** A path that reflects or refracts at smooth surfaces must satisfy the law of reflection or Snell's law at every vertex. Newton's method finds such paths by sliding the vertices along the surfaces. Can a small network, shared by all vertices and trained only on the remaining error, replace those steps or give Newton a better start?

## What is compared

The unknowns are two surface coordinates per vertex. By Fermat's principle, the gradient of optical path length `L` is zero exactly at a specular path. The energy is `E = 1/2 |dL/du|^2`.

| Arm | Description |
|---|---|
| SMS defaults | Newton with the angle-difference constraint, at most 20 iterations, tolerance 1e-5. The step is halved when it leaves the surface. Settings follow the [published source](https://github.com/tizian/specular-manifold-sampling). |
| Classical | Newton, Newton with backtracking on `E`, and Levenberg-Marquardt. Constraint, iteration limit, step cap, start and screening are tuned per scene. |
| Learned `seed`, `local` | One displacement before the classical solver, with and without residuals from eight nearby surface points. |
| Learned `step` | Up to three learned displacements, then the classical solver. |
| `grad` | [NeDO](https://arxiv.org/abs/2612.31513v2)-style control that sees residuals and history only. It is compared per iteration on all scenes and timed on three. |

Learned displacements that do not lower `E` are rejected. The strong classical start is the path through the smooth surfaces without ripples, plus random jitter. For moving lights it is last frame's path.

## Results

### Learned warm start: slower everywhere

Time to an expected 90% of all known paths, on new surfaces of the training kind, 60 problems per scene. "Same start" uses identical seeds and solver without the network. "Fastest classical" is the best arm without a network.

| Scene (vertices) | Valid tries, without → with | SMS defaults | Same start | Learned `local` | Fastest classical |
|---|---|---:|---:|---:|---:|
| glints (1) | 40.9% → 48.1% | 415 µs | 97.5 µs | 173.8 µs | 97.5 µs |
| mirror (1)* | 51.2% → 55.4% | 60.7 µs | 9.1 µs | 16.4 µs | 8.0 µs |
| caustic (1)* | 60.6% → 60.2% | 39.2 µs | 6.3 µs | 9.2 µs | 5.2 µs |
| water (1) | 99.7% → 100% | 1.1 µs | 0.38 µs | 0.79 µs | 0.34 µs |
| frosted (2) | 52.1% → 73.2% | 115 µs | 13.1 µs | 15.7 µs | 7.4 µs |
| lens (2) | 88.0% → 97.3% | 8.6 µs | 0.91 µs | 1.96 µs | 0.75 µs |
| pool (3) | 44.6% → 61.0% | 125 µs | 14.8 µs | 20.3 µs | 11.6 µs |
| slabs (4) | 92.9% → 98.9% | 19.1 µs | 1.45 µs | 3.00 µs | 1.12 µs |

\* First slot, network trained for 45 s. The other rows use the network trained for 210 s (8,368 steps, loss levelled off).

- Over all scenes and the three surface types, the learned arm took 1.3 to 3.1 times as long as the fastest classical arm. On `lens` with `choppy` surfaces the interval over resampled surfaces includes a tie. On `glints` and `pool` with `choppy` surfaces it never reached 90%.
- **The network does improve convergence**, by up to 21 points on `frosted`. One call costs as much as four to eight Newton iterations, and Newton needs only four to eleven in total.
- **Convergence is not discovery.** In the first slot the `seed` network raised valid tries on glints from 40.9% to 46.7%, yet needed 17% more tries to find 90% of the paths.
- **A costlier surface lookup rarely changes the result.** On most scenes the learned arm needs about as many surface evaluations as the best classical arm. It needs about 10% fewer on `pool`. The clearest savings are on `lens` with unseen surfaces, 184 against 295 on `choppy` and 19 against 26 on `hammered`.
- **Good classical starts matter most.** Starting near the path through the smooth surfaces and tuning Newton is 3 to 17 times faster than SMS defaults in the table above. Part of that gap is our slower derivative code for the SMS constraint. There is one exception: on `glints` with `choppy` surfaces, with 43 paths per problem on average, only the uniform SMS starts reached 90%. The tuned arms start too close to the smooth path to find the rest.

### Moving light: reuse paths, skip the network

16 problems, 24 frames. Recall is the share of an independent per-frame reference. "Fresh" is the number of new starts per frame.

| Scene, light step per frame | Reuse only | Reuse + 8 fresh | With network | No reuse, 32 fresh |
|---|---:|---:|---:|---:|
| glints, 0.05 | 67.6%, 2.1 µs | 87.5%, 9.2 µs | 87.5%, 13.8 µs | 61.9%, 25.1 µs |
| pool, 0.05 | 61.5%, 1.3 µs | 91.8%, 15.7 µs | 91.8%, 20.0 µs | 94.4%, 55.2 µs |
| caustic, 0.15 | 43.1%, 0.4 µs | 94.0%, 6.8 µs | 93.8%, 7.9 µs | 92.7%, 24.4 µs |

Times are per problem and frame. "With network" is reuse plus 8 fresh starts. Reuse alone falls to 10 to 43% recall by the last frame, because it never finds paths born at a caustic fold. On `pool`, 5.0% of tracked paths are lost per frame and the reference shows 4.6% disappearing, so tracking itself rarely fails. The reference counts only net changes per problem.

### Residual-only optimizer: robust, but too slow

This control sees the current and previous residual and its previous step. It uses no curvature and no linear solve. Share of uniform random starts on a valid path:

| Scene | Newton, 0.35 step cap, 16 / 32 iterations | NeDO-style, 16 / 32 iterations |
|---|---:|---:|
| mirror | 28% / 39% | 57% / 99% |
| caustic | 39% / 51% | 65% / 99% |
| pool | 30% / 42% | 1% / 93% |
| frosted | 36% / 52% | 3% / 82% |
| water | 97% / 97% | 100% / 100% |
| glints | 21% / 32% | 21% / 34% |
| lens | 91% / 93% | 1% / 81% |
| slabs | 88% / 92% | 0% / 2% |

The baseline in this table is capped Newton without backtracking from poor starts, not the tuned arm. Timed natively with a Newton finish, the optimizer (width 64) loses to tuned Newton on both its best and its worst scenes. Times are to an expected 90% of known paths:

| Scene, surfaces | Optimizer + Newton | Same start, no network | Tuned Newton | Tries needed, optimizer / tuned |
|---|---:|---:|---:|---:|
| mirror, new ripples | 9.3 µs | 6.9 µs | 5.6 µs | 11.9 / 7.0 |
| mirror, hammered | 27.5 µs | 17.0 µs | 15.4 µs | 32.0 / 15.9 |
| mirror, choppy | never | never | 98.1 µs | never / 95.4 |
| pool, new ripples | 43.8 µs | 15.3 µs | 13.1 µs | 11.7 / 9.4 |
| pool, hammered | 811 µs | 183 µs | 133 µs | 101.8 / 41.1 |
| slabs, new ripples | 9.7 µs | 1.6 µs | 1.3 µs | 1.0 / 1.0 |
| slabs, hammered | 9.9 µs | 2.1 µs | 1.5 µs | 1.0 / 1.0 |
| slabs, choppy | 97.4 µs | 48.8 µs | 32.3 µs | 8.2 / 9.3 |

- **Cost.** One call takes 1.5 µs on one vertex, 3.6 µs on three and 4.4 µs on four. A Newton iteration takes 0.11 to 0.28 µs.
- **Its tuning avoids the network.** On all three scenes the fastest setting started near the smooth path and handed over to Newton at the earliest allowed point.
- **A free network would not fix it here.** On mirror and pool it also needs more tries than tuned Newton. Only slabs with choppy surfaces needs slightly fewer.
- **Random starts, estimated and not run.** The optimizer needs at least 16 calls there. That is about 25 µs for one try on mirror, more than tuned Newton needs in total on new ripples.

**Still open.** A width-16 version was trained for 80 s but never timed. Whether the optimizer finds distinct paths from random starts was not measured, and five scenes were not timed.

### Noise and data

In the second slot, two arms with identical settings agreed within 3%, except 12% on `frosted` with new ripples. In the first slot they differed by up to 1.42x. Reference paths come from random search and may be incomplete. Data and logs are in [results/slot1](results/slot1), [results/slot2](results/slot2) and [results/slot3](results/slot3).

## Rules fixed before the results

- Tuning, training and test problems use different surfaces and endpoints. Learned and classical arms are tuned on the same problems. The `choppy` and `hammered` surfaces are never trained on.
- A path counts only if Snell's law or the law of reflection holds within 1e-6 rad, it is on the right branch, and every segment stays in its medium. A separate ray tracer that shares no code with the solvers checks this in the tests.
- **Convergence** is the share of starts that end on a valid path and the time per valid path. **Discovery** is the time until an expected 90% of all known paths are found. They are reported separately.
- A learned arm is useful only if it reaches the same discovery level in less time than the fastest tuned classical arm, including network cost, on held-out surfaces. Each learned arm is also run from the same starts without its network, so a gain from the starts is not credited to the network.

## Limits known in advance

- Surfaces are analytic height fields. Points stay on them without a reprojection ray, and one evaluation costs far less than a ray cast plus texture lookups in a renderer. The benchmark therefore also reports the evaluation cost at which a slower arm would break even.
- The reference is the union of paths found by many random starts. It can miss paths that are very hard to find.
- Finding paths is not rendering. An unbiased image also needs the probability of finding each path, which [SMS](https://rgl.epfl.ch/publications/Zeltner2020Specular) estimates with repeated random trials. A network that changes the starts changes that probability. Nothing here measures image error or frame rate.

## Related work

- [Specular Manifold Sampling](https://rgl.epfl.ch/publications/Zeltner2020Specular) (Zeltner et al. 2020) is the solver baseline.
- [Manifold Path Guiding](https://arxiv.org/abs/2311.12818) (Fan et al. 2023) learns where to start from earlier paths, without a neural network.
- [ART-MPG](https://arxiv.org/abs/2610.29049) (Zhao et al. 2026) trains a neural start distribution per scene from solved paths. It is compared at equal samples, not equal time.
- [Specular Polynomials](https://arxiv.org/abs/2405.13409) finds paths deterministically on triangle meshes. It is not implemented here.

## Run

Needs an ARM64 or x64 `clang++` (set `CXX` if it is not in the default LLVM folder), PyTorch and NumPy.

```powershell
python research/manifold/slot.py 10
```

This runs tests, tuning, training and benchmarks in order for at most ten minutes. Run it again to continue.

# Learned updates for specular light paths

**Status: first results from 2026-12-26, five of eight scenes.** The learned step and the learned warm start both lose to tuned Newton on time. Moving lights, longer training, the remaining scenes and the NeDO-style control are not measured yet.

**Question.** A path that reflects or refracts at smooth surfaces must satisfy the law of reflection or Snell's law at every vertex. Newton's method finds such paths by sliding the vertices along the surfaces. Can a small network, shared by all vertices and trained only on the remaining error, replace those steps or give Newton a better start?

## What is compared

The unknowns are two surface coordinates per vertex. By Fermat's principle, the gradient of optical path length `L` is zero exactly at a specular path. The energy is `E = 1/2 |dL/du|^2`.

| Arm | Description |
|---|---|
| SMS defaults | Newton with the angle-difference constraint, at most 20 iterations, tolerance 1e-5. The step is halved when it leaves the surface. Settings follow the [published source](https://github.com/tizian/specular-manifold-sampling). |
| Classical | Newton, Newton with backtracking on `E`, and Levenberg-Marquardt. Constraint, iteration limit, step cap, start and screening are tuned per scene. |
| Learned `seed`, `local` | One displacement before the classical solver, with and without residuals from eight nearby surface points. |
| Learned `step` | Up to three learned displacements, then the classical solver. |
| `grad` | [NeDO](https://arxiv.org/abs/2612.31513v2)-style control that sees residuals and history only. It is compared per iteration, not timed. |

Learned displacements that do not lower `E` are rejected. The strong classical start is the path through the smooth surfaces without ripples, plus random jitter. For moving lights it is last frame's path.

## First results

Time to an expected 90% of all known paths, on held-out surfaces of the training kind (60 problems per scene). "Same start" uses the identical seeds and solver without the network. "Learned" is the arm with the shortest time.

| Scene (vertices) | Valid tries, without → with | Same start | Learned | Fastest classical |
|---|---|---:|---:|---:|
| glints (1) | 40.9% → 43.7% (`step`) | 118 µs | 179 µs | 109 µs |
| mirror (1) | 62.8% → 64.5% (`step`) | 9.2 µs | 15.0 µs | 8.0 µs |
| frosted (2) | 52.1% → 67.4% (`local`) | 16.8 µs | 23.1 µs | 10.4 µs |
| caustic (1) | 60.6% → 60.2% (`local`) | 6.3 µs | 9.2 µs | 5.2 µs |
| pool (3) | 44.6% → 59.1% (`local`) | 34.4 µs | 42.5 µs | 24.3 µs |

- **Cost.** A Newton iteration takes 0.11 to 0.16 µs on one vertex. A network call takes 0.6 to 0.7 µs, or 1.2 to 1.4 µs with the eight-point ring. Newton needs only 5 to 8 iterations.
- **A free network would rarely help.** By surface evaluations alone, the best learned arm needs at most 4% fewer than the best classical arm, or more, except on `pool`. There it needs 4% fewer on new ripples and 22% fewer on `hammered`.
- **Better convergence is not better discovery.** On glints the `seed` network raises valid tries from 40.9% to 46.7%, but needs 17% more tries to find 90% of the paths.
- **The macro start matters more than learning.** SMS defaults took 505 µs on glints.

**Read these with care.** Two arms with identical settings differed in time by up to 1.42x (`pool`), so gaps below that are not established. The networks trained for only 45 seconds each, 530 to 1,750 steps. On `choppy` surfaces most arms never reached 90%. Logs and data are in [results/slot1](results/slot1). `bench.py` at commit 3311c27 produced them. The current version uses more timing repeats and an explicit identical-settings check.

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

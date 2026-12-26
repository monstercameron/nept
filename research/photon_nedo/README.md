# Frozen cloth network on photon relaxation

**Result, 2026-12-26: stop.** The released cloth network does push photons apart, without any training. But moving them made the image worse in every scene, and 30 cheap classical steps spread them further than the network did at any step count.

**Question.** The range moves its cloth with a small trained network, [NeDO](https://zhoujingyu.com/nedo.pdf). It reads a force on every vertex and proposes the next move. Can the same released weights also relax photons?

## Results

Fresh scenes are two `waves` and two `cross` scenes, one frame each. All 15 unit tests pass. Data: [first run, unedited](results/first.json) and [follow-up](results/followup.json).

**Images: failed.** Every method could choose its number of steps, and each chose the least motion it was offered. Not moving still won in all four scenes.

| Method | RMSE / mean | Fold sharpness | Peak offset, pixels |
|---|---:|---:|---:|
| `still` | 0.441 | 0.797 | 0.34 |
| `nedo` | 0.463 | 0.778 | 0.35 |
| `classic` | 0.498 | 0.753 | 0.40 |

`nedo` beats `classic` here only because it moved the photons less. More motion is worse: after 30 steps on the tuning scenes, the combined image error is about 0.45 for both, against 0.23 for not moving.

**Known answers: failed.** Light leaking past the bright edge, where none belongs. The limit set beforehand was 0.5%.

| Light | `nedo`, limited | `nedo`, unlimited | `classic`, limited | `classic`, unlimited |
|---|---:|---:|---:|---:|
| `(u^2, v)` | 3.7% | 5.3 to 6.9% | 3.9 to 4.0% | 5.1 to 6.1% |
| Two-sided fold | 4.9 to 5.6% | 7.1 to 8.7% | 5.3 to 5.6% | 6.4 to 7.6% |

Classical relaxation leaks about as much, so relaxation itself is at fault, not just the network. The light left of the first quarter stayed within 0.7 points in the limited version. That number alone would have hidden most of the damage. Relaxation only helped where the light really was even and the photons were random.

**Energy: real transfer, no practical gain.** The preset energy rule passed at 30 steps, but unfairly: both methods had their best setting at the end of their search range. The follow-up widened both ranges after the results were known. Share of the energy left, mean of the fresh scenes:

| Steps | `classic` | `nedo` | `nedo` against `classic` |
|---:|---:|---:|---|
| 1 | 0.693 | 0.593 | 15% lower |
| 4 | 0.359 | 0.276 | 23% lower |
| 10 | 0.227 | 0.233 | 3% higher |
| 30 | 0.207 | 0.217 | 5% higher |

Differences are means of logarithms. The network is ahead only at few steps, and one of its passes needs far more operations than 30 classical steps. Its best `rho` for 1 and 4 steps is still at the end of the range, and so is the classical step size from 4 steps on.

**Orientation: strongly sensitive.** Turning the same planar problem changes the displacements by 63 to 95%, although the energy reached is nearly the same.

**The trained weights matter.** With shuffled weights, 0.56 of the energy is left after 30 steps in the first run, against 0.24.

**Not shown.** Four scenes and one frame each, one fixed low-discrepancy photon pattern in the images, no flicker test, no timing. A network trained on image error is not ruled out.

## Why speed is not the question

Counted from the matrix sizes, one network pass needs 102,528 multiply-adds per photon. The guarded version below needs two passes. Thirty classical iterations need a few thousand operations per photon.

With 8,000 emitted photons, about 2,800 land in the image, so one pass is about 0.28 billion multiply-adds. If one processor core sustains 50 billion per second (an assumption, not a measurement), a single pass takes about 6 ms. The smaller frame budget in the [photon baseline](https://github.com/monstercameron/nept/tree/research/opus-manifold/research/photon_relaxation) is 4 ms for everything.

So this test looks at quality only. A pass would justify a cost study and is **not** a speed claim.

## What is exact and what is not

| Part | Status |
|---|---|
| Weights | Exact. The packed file from `public/range/nedo`, checked by SHA-256 and never changed. |
| Network | Port of `src/range/nedo.wgsl`: same layers, normalisation, half-precision storage, tanh form of GELU, fixed-point mean and clamped log step. Rounding order differs slightly. A second implementation with the shader's index arithmetic checks it. The shader itself is not run. |
| Force scaling and history | Same rules: force and previous force divided by the current RMS over free vertices, previous move divided by the current step size, all clipped at 10. History holds the move after projection. |
| Force | **Replaced.** Cloth stretching, bending, contact, gravity and inertia are gone. The energy is the sum of `(1 - distance / reach)^2 / 2` over neighbour pairs. With equal radii its scaled gradient is the baseline's repulsion step. |
| Neighbours | **Approximation.** The 6 nearest photons on the same surface and ray sheet, made mutual, plus the photon itself. Cloth has a regular mesh; photons do not. |
| Position | Landing points are fixed inputs. Only the displacement is optimised. Force and move are both projected onto the tangent plane of the floor, which is x and z in cloth space. The dropped normal part is reported. |
| Length | **Approximation.** Each photon's neighbour radius stands for `rho` cloth metres. This is an exact change of variables, so scene units cancel. The value of `rho` is a guess and is searched. |
| Projection | Body and floor contact are replaced by the baseline's limit of one photon footprint. Photons near the image border are pinned, using the network's own rule for pinned vertices. |
| Momentum | No velocity and no carry-over between frames. As in the shader, history restarts with every solve. Neighbours are fixed within a solve, so history never crosses a change of neighbours. |

The tracer, splatting, reference images and metrics are the baseline's own, read from commit `cb62602` through git. They are not copied into this folder. Its own tests and gate have not been run here.

## Safeguards

- **Flux.** Every photon keeps its energy. The code stops if the image total differs from the landed flux.
- **No force, no motion.** The raw network can push photons even without a force. The guarded version averages over a half turn, which cancels this exactly, and drops any move that goes uphill in energy. `raw` shows what happens without both guards.
- **Image bias.** Lower energy can still be a worse image, because even spacing is wrong where light is really concentrated. Fold position, fold sharpness and flux in 8x8 pixel blocks are therefore checked separately.
- **Known answers.** Even light on `(u, v)` is mapped to `(u, v)`, to `(u^2, v)` and to the same shape as a two-sided fold. For the last two, exactly half the light must lie in the first quarter of the width. The test reports signed mass drift, leakage past the bright edge and error against not moving, with and without the footprint limit. That separates what the network does from what the limit prevents.
- **Orientation and scale.** The network was never built to ignore direction. The same planar problem is repeated turned by 90 and 45 degrees, on a wall, and tilted. A change above 10% in the displacements is flagged. Results for every `rho` show the scale sensitivity.

## Controls

| Arm | Purpose |
|---|---|
| `still` | No motion, with the best of nine kernels, including the baseline's stretched footprints |
| `classic` | Baseline repulsion on the same neighbours, with optional momentum |
| `scrambled` | Same network with the numbers shuffled inside each matrix |
| `step_only` | The network's step size with a plain downhill direction |
| `no_graph` | Network without neighbour messages, for information |
| `raw` | Network without the guards, for information |

`classic`, `nedo`, `scrambled` and `step_only` each get six settings, chosen on the same scenes.

## Rules fixed before the first run

Settings are chosen on the baseline's two tuning scenes. Fresh scenes are `waves` and `cross` with seeds 1000 and 1001, from the baseline's training range. Its gate and confirmation seeds are never used. "Better" means at least 5% lower on average and lower in every scene.

1. **Stop early.** On the tuning scenes, the network must leave less energy than `classic` at any iteration count up to 30, and less than `scrambled` and `step_only` at the same count. If it only beats `classic` at an equal number of steps, the finding is "transfers, but not useful".
2. **Fresh energy.** The same comparisons must hold on the fresh scenes, at the iteration count chosen in step 1.
3. **Images.** On the fresh scenes, the geometric mean of the two image errors must be better than `still`, `classic`, `scrambled` and `step_only`. Each arm uses its own best kernel and iteration count.
4. **No side effects.** Against `still`: block flux error at most 5% higher, peak offset at most 0.1 pixel higher, signed offset at most 0.05 pixel higher, sharpness at most 0.05 lower.
5. **Known answers.** With the footprint limit, mass drift and leakage stay within 0.5% of the light, and the error does not exceed that of not moving.

Failing any rule ends the zero-shot idea in this form. It does not rule out a network trained on photons. Four fresh scenes and one frame each are too few for a positive claim, and flicker is not tested.

## Run

Needs `clang++` and NumPy, on one processor thread. Generated files stay in this folder. The first number is the time limit in minutes, checked between solves.

```powershell
cd research/photon_nedo
python -B -m unittest -v test_nedo
python -B run.py 9 --all   # continues after an early stop; the verdict stays
python -B followup.py
```

The first run took 111 seconds and the follow-up 42 seconds. NeDO is by Jingyu Zhou and colleagues, under Apache-2.0; see [the asset notices](../../public/range/ASSETS_LICENSES.md).

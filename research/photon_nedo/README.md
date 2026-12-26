# Frozen cloth network on photon relaxation

**Status, 2026-12-26: UNTESTED.** Design and code only. Nothing here has been run, compiled or imported, and there are no results.

**Question.** The range moves its cloth with a small trained network, [NeDO](https://zhoujingyu.com/nedo.pdf). It reads a force on every vertex and proposes the next move. Can the same released weights, without any training, also relax photons?

**Expected answer: probably no.** The network was trained on cloth, and it is expensive. This test is built to find that out cheaply.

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

The tracer, splatting, reference images and metrics are the baseline's own, read from commit `cb62602` through git. They are not copied into this folder. The baseline is itself untested so far.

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

## Rules fixed before any run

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
python -B run.py 5        # add --all to continue after an early stop; the verdict stays
```

Expected run time is one to three minutes, estimated from operation counts. NeDO is by Jingyu Zhou and colleagues, under Apache-2.0; see [the asset notices](../../public/range/ASSETS_LICENSES.md).

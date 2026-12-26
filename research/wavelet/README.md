# Wavelet transport tables for a moving lamp

**Question.** Can a small set of transport tables replace the full ray-list gather that `cells_1` pays once and
`cells_2` pays twice per frame?

**Answer.** Yes for moving lights in fixed geometry. No network is used.

- `linear_n64r_4g` has lower mean, max, reversal and jump error than `cells_2` on both doorway seeds, in 37-38% of its
  frame time.
- `linear_n16` keeps no history and never reads the ray list. It takes 27-28% of the `cells_1` frame time. Its error
  is lower on every score except the mean on seed 80722.
- Rebuilding after a surface change is about 11-13 times slower than for the cell methods. Moving geometry is a no-go
  in this form.

## Results

Doorway, grid 72, 44,544 patches, 4,096 rays per patch. Image error in % against the converged solution of the same ray
list. Lamp path: 48 frames out and back, reversal at frame 25, jump at frame 49. Frame time is the median for lamp update,
light, tone mapping and image copy. Methods alternate in one run per seed.

| Seed | Method | Mean | Max | Frame 25 | Jump | Frame ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| 10138 | cells_1 | 0.0526 | 0.2327 | 0.2327 | 2.2224 | 4.77 | 7.78 |
| 10138 | cells_2 | 0.0140 | 0.0608 | 0.0608 | 0.5346 | 9.49 | 14.60 |
| 10138 | linear_0 | 0.1494 | 0.1748 | 0.1223 | 0.1036 | 1.34 | 1.77 |
| 10138 | **linear_n16** | 0.0517 | 0.0620 | 0.0386 | 0.0354 | **1.34** | 1.79 |
| 10138 | linear_n64r_8g | 0.0174 | 0.0267 | 0.0095 | 0.0314 | 2.87 | 3.42 |
| 10138 | **linear_n64r_4g** | 0.0113 | 0.0239 | 0.0045 | 0.0300 | **3.51** | 4.12 |
| 10138 | linear_1 | 0.0055 | 0.0068 | 0.0040 | 0.0320 | 6.70 | 8.16 |
| 80722 | cells_1 | 0.0574 | 0.1737 | 0.1737 | 4.2199 | 4.66 | 7.69 |
| 80722 | cells_2 | 0.0154 | 0.1238 | 0.1238 | 0.9095 | 8.06 | 9.18 |
| 80722 | linear_0 | 0.2908 | 0.3724 | 0.2757 | 0.2134 | 1.19 | 1.37 |
| 80722 | **linear_n16** | 0.0912 | 0.1086 | 0.0856 | 0.0754 | **1.27** | 1.56 |
| 80722 | linear_n64r_8g | 0.0243 | 0.0382 | 0.0197 | 0.0505 | 2.66 | 3.50 |
| 80722 | **linear_n64r_4g** | 0.0140 | 0.0300 | 0.0069 | 0.0477 | **3.08** | 4.57 |
| 80722 | linear_1 | 0.0082 | 0.0121 | 0.0070 | 0.1309 | 5.80 | 6.56 |

Names: `linear` is the basis, `n16` the stored links per patch, `r` a second solve, `4g` one in four patches re-gathered
per frame with the jump gate. `linear_1` re-gathers every patch once per frame.

**Against independent path tracing** (8,192 paths per pixel, linear RGB error %, floor = converged patch solution):

| Seed | Frame | Floor | cells_1 | cells_2 | linear_0 | linear_n16 | linear_n64r_4g |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10138 | 25 | 1.96 | 2.01 | 1.96 | 1.96 | 1.96 | 1.96 |
| 10138 | 49, jump | 1.47 | 3.22 | 1.59 | 1.50 | 1.47 | 1.47 |
| 80722 | 25 | 2.21 | 2.25 | 2.21 | 2.24 | 2.22 | 2.21 |
| 80722 | 49, jump | 6.85 | 9.01 | 6.91 | 6.85 | 6.85 | 6.85 |

**Darker room at the jump**, the light-leak check, error % against the converged reference:

| Seed | Room | cells_1 | cells_2 | linear_0 | linear_n16 | linear_n64r_4g |
|---|---|---:|---:|---:|---:|---:|
| 10138 | rear | 4.04 | 1.04 | 0.13 | 0.05 | 0.04 |
| 80722 | front | 6.21 | 1.54 | 0.26 | 0.09 | 0.06 |

**What the numbers do not show.** Two converged solutions from independent ray lists differ by 0.71-1.12% on these
frames. Every steady-motion difference in the first table is far below that. The gains that can be seen are the jump and
the frame time.

### Layouts not used for tuning

The settings were chosen on the doorway, so its seeds are not a clean held-out test for them. One run each, seed 10138:

| Layout | Method | Mean | Max | Frame 25 | Jump | Frame ms |
|---|---|---:|---:|---:|---:|---:|
| gallery | cells_1 | 0.0439 | 0.0825 | 0.0799 | 0.6781 | 3.41 |
| gallery | cells_2 | 0.0099 | 0.0420 | 0.0305 | 0.4730 | 6.56 |
| gallery | linear_n16 | 0.0482 | 0.0846 | 0.0418 | 0.0435 | 1.08 |
| gallery | linear_n64r_4g | 0.0109 | 0.0423 | 0.0058 | 0.0331 | 2.59 |
| simple | cells_1 | 0.0464 | 0.0833 | 0.0633 | 0.4714 | 3.82 |
| simple | cells_2 | 0.0101 | 0.0411 | 0.0197 | 0.4314 | 7.55 |
| simple | linear_n16 | 0.0295 | 0.0749 | 0.0218 | 0.0267 | 1.06 |
| simple | linear_n64r_4g | 0.0101 | 0.0384 | 0.0055 | 0.0196 | 2.73 |

`linear_n64r_4g` beats `cells_1` on every score in both. Against `cells_2` it is slightly worse on the gallery's mean and
max. On the simple layout the mean is a practical tie.

## Method

Unknown `x` is reflected light per patch: `x = rho*F(e+x)`. `F` is the project's shared ray list. Each of the 696 cells
holds 64 patches. `P` spans a few functions per cell, `M` is its dual, `Q = I-PM`.

    x = rho*( F e  +  F P M x  +  z ),        z ~ F Q x

| Term | How | Exact for the ray list? |
|---|---|---|
| `F e`, direct light | Transposed ray list. Only emitting patches visit the patches that see them | Yes, for any lamp on listed surfaces |
| `F P`, light from smooth cells | Integer table per patch: hit count and hit-position moments per visible cell | Yes |
| `M x`, all bounces | `c = (I - M rho F P)^-1 M rho (F e + z)`, stored dense inverse per colour | Yes, for the reduced equation |
| `z`, missing detail | The strongest patch links, plus an optional rest that is remeasured on some patches each frame | Approximate |

The basis is `1, u, v` in each cell, the space of linear multiwavelets with two vanishing moments [1, 2]. The
complement `Q` then holds no smooth gradient, so little light is left to transport. The rest is the residual idea of
two-level Monte Carlo [3], with stored links and a slow refresh instead of random samples and a network. Precomputed
wavelet transfer for relighting is established work [4]. New here is only the combination, and its comparison with this
project's solvers.

`z` estimates `F Q x`, not `Q F Q x`. Its cell mean is real light and must not be projected out.

The gate drops the stored rest when direct light changes by more than half in one frame. The threshold was set once and
not tuned.

## Costs

One run, seed 10138, medians. An earlier run of the same script, with a slower full gather, needed 2.6 times as long for the
`linear_0` tables and 2.8 times for `cells_1`.

| Stage per frame | ms | | Build | ms | | Memory | MB |
|---|---:|---|---|---:|---|---|---:|
| Direct light, 576 of 5,184 listed patches lit | 0.42 | | Ray projection | 8 | | Visible cell blocks (38% of pairs) | 70 |
| of which finding the lit patches | 0.04 | | Visible blocks and coupling | 8 | | Inverse, 3 colours | 52 |
| Restrict to cells | 0.03 | | Inverse, 2,088 unknowns | 38 | | Emitter columns, ceiling only | 85 |
| Coarse solve | 0.25 | | Emitter columns, ceiling | 60 | | 16 / 64 links per patch | 3 / 11 |
| Table gather | 0.39 | | Emitter columns, all patches | 367 | | Emitter columns, all patches | 730 |
| Split and apply 16 / 64 links | 0.16 / 0.18 | | Strongest links | 350 | | Ray list, needed by the refresh | 730 |
| Full gather, for comparison | 3.10 | | | | | Cell hit table of `cells_*` | 62 |

`linear_n16` needs about 0.21 GB at run time, because the ray list can be dropped. `cells_1` needs about 0.80 GB and
`linear_n64r_4g` about 0.95 GB.

Cold rebuild, unsorted rays, surfaces changed and no history, up to the finished image:

| Method | Total ms | Tables ms | Error % |
|---|---:|---:|---:|
| cells_1 | 37 | 19 | 1.60 |
| cells_2 | 43 | 19 | 0.42 |
| linear_0 | 124 | 110 | 0.10 |
| linear_n16 | 489 | 476 | 0.035 |
| linear_n64r_4g | 481 | 465 | 0.030 |

At the frame times above, the extra build pays off after roughly 130 frames for `linear_n16` against `cells_1`, and
70-90 frames for `linear_n64r_4g` against `cells_2`. The link builder counts whole dense rows and has not been optimised.

## Ablations and what failed

| Change | Doorway 10138 / 80722 | Reading |
|---|---|---|
| Cell means instead of the linear basis, `mean_0` | mean 1.11 / 1.35%, linear 0.15 / 0.29% | The basis is the main gain |
| One more Haar level, `haar_0` | mean 0.36 / 0.50% | Worse than linear with more functions |
| Quadratic basis, `quadratic_0` | mean 0.08 / 0.14%, 3.0 / 2.9 ms | More accurate, but links are cheaper |
| Second table `M F` for the mean of moved detail | jump error 0.104 to 0.083% (seed 10138, analysis only) | Small gain, dropped |
| Refresh without links, `linear_4g` | mean 0.034 / 0.052%, jump 0.06 / 0.16% | Beats `cells_1`, misses the `cells_2` mean |
| No gate, `linear_4` | jump 0.08 / 0.32%, gated 0.06 / 0.16% | Stale correction hurts after a jump |
| Whole cells at a time, `linear_8c` | jump 0.12 / 0.41%, spread rows 0.09 / 0.35% | No benefit |
| Random ray subset, `linear_mc8` | mean 0.07 / 0.10%, 4.2 / 4.5 ms | Costs a gather over all patches, noise adds little |
| Lamp through the cell tables, `linear_nodirect` | mean 0.53 / 0.59% | Direct light must be exact |
| More links, `linear_n256r` | mean 0.039 / 0.058%, 64 links 0.041 / 0.066% | Levels off |

- **A wrong guess.** I expected `F Q x` to be mostly sampling noise and not worth compressing. It correlates 0.99 with
  an independent ray list. For the linear basis, 16 links per patch recover 76% of it and 64 recover 86%.
- **Stale against noisy.** After the jump on seed 80722 the ungated refresh `linear_8` has 0.35% error, no correction 0.21%
  and the random subset 0.10%. Against path tracing all three are within 0.02 points of the floor.
- **Learned correction.** Not tried. The analytic version already sits on the path-tracing floor, so nothing measurable
  is left to learn in this test.

## Limits

- One GPU (RTX Spark N1X), one grid, one lamp path, two doorway seeds plus one seed each for two layouts. No path-traced
  images exist for those two layouts.
- Absolute times moved between runs: `cells_1` took 4.05-6.57 ms for the same work on seed 10138. Compare within one run
  only. A resident model server held GPU memory throughout, at about 1% load between runs.
- Albedo is constant per cell here. Textures would need the coupling and inverse per colour.
- Only ceiling patches are listed as possible emitters. Listing every patch costs 730 MB and about 370 ms.
- Diffuse light only. A geometry change invalidates every table.

## Reproduce

The study reads the patch-solver branch and writes nothing there. It expects commit `62ccf2a` of
`research/opus-patch-solver` in `../NePT-PatchSolver`, or a path in `NEPT_PATCH_SOLVER`. Path-traced references come from
that study's cache and are skipped if missing. The per-room score comes from `research/transport_controls/doorway.py`,
commit `6309fb5`, found through `NEPT_CONTROLS`, and is optional. Run one job at a time from this folder:

    python -m unittest test_wavelet
    python bench.py --part quality --twin --seed 10138
    python bench.py --part both --tag _mix --seed 10138 --arms linear_0 linear_n16 linear_4g linear_1 \
        linear_n16r_16g linear_n16r_8g linear_n16r_4g linear_n64r_8g linear_n64r_4g --base cells_1 cells_2
    python analysis.py --part detail
    python analysis.py --part cost
    python summary.py

The 12 tests check that the tables and direct light equal the ray list, that the stored inverse gives the fixed point
of the reduced equation, linearity in the lamp, independence from history, the gate, and convergence to the reference.
A pilot on 12 cached validation rooms at grid 18 (CPU) gave 0.95% error for cell means and 0.07% for the linear basis.
That script is not part of this folder.

## Sources

For 1-4 only abstracts, project pages or, for 3, part of the HTML version were read.

1. Gortler, Schröder, Cohen, Hanrahan. [Wavelet Radiosity](https://graphics.stanford.edu/papers/wavrad/). SIGGRAPH 1993.
2. Schröder, Gortler, Cohen, Hanrahan. [Wavelet Projections for Radiosity](https://graphics.stanford.edu/papers/wavelet).
   Eurographics Workshop on Rendering 1993.
3. Dereviannykh, Klepikov, Hanika, Dachsbacher.
   [Neural Two-Level Monte Carlo Real-Time Rendering](https://arxiv.org/abs/2412.04634). 2024.
4. Hašan, Pellacini, Bala.
   [Direct-to-Indirect Transfer for Cinematic Relighting](https://w1.graphics.cornell.edu/pubs/2006/HPB06.pdf). SIGGRAPH 2006.

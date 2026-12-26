# Adding light samples where they are needed: the control for the sliding net

**Status: unit tests pass (21) and settings are tuned on the 14 dev scenes. No test split has been opened. The paired comparison with sliding is still to run.** See [Dev results](#dev-results).

The [sliding-sample study](https://github.com/monstercameron/nept/tree/research/transport-controls/research/sliding_samples) (`slide2d-v1`, pinned at `6e0a503`) asks whether a net of 2,304 light samples should slide toward shadow edges. This folder holds a strong simple rival: no learning, no sliding, just more samples near edges. It follows that study's interface, scenes and scoring and copies none of them.

## Methods

| Name | Sees current light before placing? | Old values in the picture? | Role |
|---|---|---|---|
| `adaptive_pilot` | yes, through paid samples | no | causal rival |
| `adaptive_reuse` | yes, through paid samples | yes, after paid rechecks | causal rival |
| `adaptive_history` | no, one batch of queries | no | causal rival, same information as the sliding net |
| `adaptive_oracle` | yes, **free** 1024 x 1024 image | no | **privileged**, never ranked |
| `adaptive_pilot_nolead` | as `adaptive_pilot` | no | ablation: no motion prediction |
| `adaptive_history_still` | as `adaptive_history` | no | ablation: edges assumed to stay put |
| `adaptive_reuse_unlimited` | as `adaptive_reuse` | yes | ablation: more than 2,304 vertices stored |

All but the last keep at most 2,304 vertices as well as 2,304 queries, so they match the net in light and in storage. The fixed 48 x 48 grid is the benchmark's own `fixed`.

## How it works

**Mesh.** Right triangles, each split at the middle of its longest side. A split forces the neighbour to match, so there are no T-junctions, and every vertex is a light sample. The structure is a right-triangulated irregular network [1].

**Where to add.** Each triangle gets an error estimate: the smaller of its light contrast and twice its recent bend, meaning how far a new sample fell from the straight line between its neighbours. A plain ramp scores zero. The bend halves with each split of smooth light but stays large at a sharp edge. The splits that should remove the most error go first, in batches.

**What it pays for.** Everything goes through `meter.query` with a tag: `pilot`, `lead`, `explore`, `invalidation`, `vertex`, `refresh`. Checks that never become vertices are reported as `unused`. Interpolation costs no light and counts as method time.

**No visible edge.** At a cold start, or when all pilots agree, samples go to the largest gaps until something shows up. Every frame a share also checks a fixed tour of spots between the pilots.

**Leading a moving edge.** Edge points of the last two frames are matched by position, direction and contrast, which gives a speed along the edge normal. The two sides of a thin shadow face opposite ways and cannot be confused.
- `adaptive_pilot` checks both sides of each predicted edge, but only where the pilots see nothing. It needs no prediction elsewhere, since it sees the current frame.
- `adaptive_history` moves its last picture by that speed and refines on it. The prediction is spread over its own recent error, so an uncertain edge gets a wider band.

**Old values.** `adaptive_reuse` scales old values by the brightness change at the pilots, then pays to recheck points beside old edges. One mismatch voids that pilot cell and its eight neighbours. Reused values are marked age -1, meaning estimated. Leftover queries renew the oldest ones.

## What the literature suggests

| Source | Finding used here | How read |
|---|---|---|
| Adaptive shadow maps [2] | Dense samples only at shadow boundaries, ranked by benefit against cost | paper |
| Adaptive frameless rendering [3] | Feedback from old samples steers new ones; some samples must stay unguided or new motion is missed | paper |
| Temporal gradients [4] | Re-evaluating a few old samples at the same place shows what changed; they use one in every 3 x 3 pixels | paper |
| Adaptive irradiance caching [5] | Add records where interpolation visibly breaks; neighbours limit each other so small features are not missed | parts of the paper |
| Irradiance gradients [6] | Sample spacing should follow the rate of change | abstract |
| Low-density antialiasing [7] | A coarse pass decides where a second pass goes | abstract |

The combination is ours. No novelty is claimed.

## Rules fixed before any run

1. **Tuning.** Each of the four tuned methods gets 12 settings on the same 14 dev scenes as the sliding methods. Scoring uses 457 pixels, not 256; see below. Ablations inherit their parent's setting.
2. **The rival.** For decision 2 of the benchmark, the rival is the causal method with the lowest dev error among `adaptive_pilot`, `adaptive_reuse` and `adaptive_history`. `choose` prints it and stores it before any test split is opened.
3. **Same information.** Also report the best sliding method against `adaptive_history`. If sliding beats only that one, its gain depends on forbidding a look at the current frame.
4. **Privileged runs decide nothing.** `adaptive_oracle` only shows how much better placement could get.

## Dev results

Tuning scores, so slightly optimistic: each row is the best of 12 settings on these same 14 scenes. All numbers are percent of mean light. Times are NumPy on a CPU with 8 busy workers (6 for the oracle), so they are rough.

| Method | All | Hard, moving | Penumbra | Near edge | Flicker | Method ms | Query calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| `adaptive_pilot` | 0.115 | 0.153 | 0.082 | 1.29 | 0.12 | 34 | 10.2 |
| `adaptive_reuse` | **0.114** | 0.153 | 0.081 | 1.29 | 0.12 | 42 | 9.7 |
| `adaptive_history` | 0.139 | 0.192 | 0.096 | 1.50 | 0.16 | 67 | 1.0 |
| `adaptive_oracle` (privileged) | 0.116 | 0.156 | 0.081 | 1.33 | 0.13 | 14 | 1.0 |

- **The rival is `adaptive_reuse`,** by the rule above. Its lead over `adaptive_pilot` is 0.0005 points, which is a tie. Reusing old samples bought almost nothing.
- **Seeing the current frame helps.** `adaptive_history` has 21% more error than `adaptive_pilot`.
- **Free current light does not help further.** The oracle uses the same placement rule, so it is not an upper bound on what placement could do.
- **Against sliding, unpaired:** the sliding study reports 0.175% for its best method on these scenes. That was scored at 256 pixels in a separate run, so it is a hint and not a result.
- **Not measured yet:** the ablations, so nothing is known about whether motion prediction helps.

### The scoring grid can line up with the mesh

Mesh vertices here sit on a regular lattice. With base 16, the centres of a 256-pixel image fall exactly on it, so the score reads samples back and misses the error between them. The first tuning run picked such a setting. `check_alignment.py` scores the same frames on several grids (`adaptive_pilot`, 6 dev scenes, 4 frames, percent):

| Pixels | 256 | 384 | 457 | 601 | 1021 | 1423 |
|---|---:|---:|---:|---:|---:|---:|
| base 16, power 1 | 0.147 | 0.145 | 0.153 | 0.154 | 0.154 | 0.154 |
| base 16, power 2 (first choice, withdrawn) | **0.121** | 0.174 | 0.180 | 0.181 | 0.181 | 0.181 |
| base 24, power 1 (chosen now) | 0.149 | **0.167** | 0.146 | 0.145 | 0.145 | 0.145 |
| base 24, power 2 | 0.153 | 0.173 | 0.147 | 0.146 | 0.146 | 0.146 |

- All four methods were retuned at 457 pixels, a prime that agrees with 1423 within 1% for all six settings checked. The grids of 12 settings did not change. The withdrawn run is kept in `results/superseded_256/`.
- **The benchmark's own 384 pixels overstate the chosen setting's error by about 15%.** The sliding study's check shows `fixed` and `slide_predict_5` changing by under 1% between 256 and 1152 pixels, so the bias hits only these meshes. A paired comparison should use 457 pixels or another size that does not line up.

## Running

One experiment at a time, through the project's lock. From this folder, with `research/sliding_samples` of the benchmark on `PYTHONPATH`:

```
python -m unittest -v test_adaptive
python tune_adaptive.py tune pilot      # then reuse, history, oracle
python tune_adaptive.py choose
python show_dev.py
python check_alignment.py
```

For the benchmark's `run.py`, add this folder to `PYTHONPATH` and pass `--extra adaptive:make_methods`. `make_methods()` refuses to run without `adaptive_tuned.json`, or if `adaptive.py` or `bench.py` changed after tuning. For debugging, untuned instances come from `variants(DEFAULTS)`.

## Limits

- **More waiting for light.** `adaptive_pilot` and `adaptive_reuse` query in up to 24 dependent batches per frame. The sliding net queries once. On a GPU that matters, and equal sample counts hide it. The benchmark records `query_calls`.
- **Small features.** A shadow that fits between pilots can be missed for some frames. With the chosen `adaptive_pilot` settings one lap of the tour takes 13 frames, and all 15 spots per cell take 188, longer than a scene. Edges seen before are followed separately. The fixed grid has no such delay above its own spacing.
- **Tuning reach.** The 12 settings of `adaptive_reuse` did not include `power`, and its other options barely mattered. It may be under-tuned.
- **Constant speed.** Prediction does not handle acceleration or turning. An edge that moves further per frame than another edge of the same direction is away can be mismatched.
- **Reuse can be wrong.** An edge that moves less than the rechecks can detect leaves slightly stale values until a later check. Values older than the age limit are dropped.
- **Noise.** The benchmark light has none. With noisy samples the bend estimate would chase noise.
- **Test splits.** I read `bench.py`, including the definitions of the held-out shapes and motions, before writing this. Light drift in the benchmark is one reason reuse scales old values. No setting was fitted to a scene.

## Sources

1. Evans, Kirkpatrick, Townsend, Right-Triangulated Irregular Networks, Algorithmica 2001. https://doi.org/10.1007/s00453-001-0006-x (abstract only)
2. Fernando, Fernandez, Bala, Greenberg, Adaptive Shadow Maps, SIGGRAPH 2001. https://www.cs.cornell.edu/~kb/publications/ASM.pdf
3. Dayal, Woolley, Watson, Luebke, Adaptive Frameless Rendering, EGSR 2005. https://arxiv.org/abs/2510.15876
4. Schied, Peters, Dachsbacher, Gradient Estimation for Real-Time Adaptive Temporal Filtering, HPG 2018. https://doi.org/10.1145/3233301
5. Křivánek, Bouatouch, Pattanaik, Žára, Making Radiance and Irradiance Caching Practical, EGSR 2006. https://cgg.mff.cuni.cz/~jaroslav/papers/2006-egsr/2006-egsr-krivanek-rcadapt-fin-electronic.pdf
6. Ward, Heckbert, Irradiance Gradients, 1992. https://floyd.lbl.gov/radiance/papers/erw92/paper.html
7. Mitchell, Generating Antialiased Images at Low Sampling Densities, SIGGRAPH 1987. https://doi.org/10.1145/37402.37410

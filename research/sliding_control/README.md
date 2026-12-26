# Adding light samples where they are needed: the control for the sliding net

**Status: code and plan only. Nothing here has been run, imported or compiled, including the tests. There are no results.**

The [sliding-sample study](https://github.com/monstercameron/nept/tree/research/transport-controls/research/sliding_samples) (`slide2d-v1`, pinned at `8ef1f63`) asks whether a net of 2,304 light samples should slide toward shadow edges. This folder holds a strong simple rival: no learning, no sliding, just more samples near edges. It follows that study's interface, scenes and scoring and copies none of them.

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

The combination is ours and untested. No novelty is claimed.

## Rules fixed before any run

1. **Tuning.** Each of the four tuned methods gets 12 settings on the 14 dev scenes at 256 pixels, the same as the sliding methods. Ablations inherit their parent's setting.
2. **The rival.** For decision 2 of the benchmark, the rival is the causal method with the lowest dev error among `adaptive_pilot`, `adaptive_reuse` and `adaptive_history`. `choose` prints it and stores it before any test split is opened.
3. **Same information.** Also report the best sliding method against `adaptive_history`. If sliding beats only that one, its gain depends on forbidding a look at the current frame.
4. **Privileged runs decide nothing.** `adaptive_oracle` only shows how much better placement could get.

## Running

These need Python with NumPy, and a grant for the experiment slot. `run.py` hashes extra modules from its own folder, so the files must sit beside it. In a scratch checkout of the benchmark at `8ef1f635353e4a80f0904ed71252eac4608c05ad`, from the repository root:

```
git checkout <commit of this folder> -- research/sliding_control
cp research/sliding_control/*.py research/sliding_samples/
cd research/sliding_samples
python -B -m unittest -v test_adaptive
python -B tune_adaptive.py tune --part 0/14    # parts 0 to 13, side by side
python -B tune_adaptive.py choose
python -B run.py test --part 0/8 --extra adaptive:make_methods    # after the sliding methods are tuned too
```

`make_methods()` refuses to run without `adaptive_tuned.json`, or if `adaptive.py` or `bench.py` changed after tuning. For debugging, untuned instances come from `variants(DEFAULTS)`.

**Open point for the benchmark:** `run.py` hashes `adaptive.py` but not `adaptive_tuned.json`. Do not retune between test parts, or add that file to `result_code`.

## Limits

- **More waiting for light.** `adaptive_pilot` and `adaptive_reuse` query in up to 24 dependent batches per frame. The sliding net queries once. On a GPU that matters, and equal sample counts hide it. `batches` is in every frame's info, but `run.py` does not keep it.
- **Small features.** A shadow that fits between pilots can be missed for some frames. With the default settings one lap of the tour takes 3 frames, and all 15 spots per cell take 34. The fixed grid has no such delay above its own spacing.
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

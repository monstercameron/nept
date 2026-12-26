# Per-patch proposals with exact step lengths

**Question.** Does a small shared network that proposes a separate change for every patch, with exact 3×3 math choosing the step, light the small diffuse rooms faster than exact-3 at equal image quality? The divided doorway room decides.

**Answer.**

- **The network: no-go.** At equal gathers it lowers doorway error by about 9 to 24% against exact-3. After its own running cost, that is roughly break-even in time. More training and a larger network did not change this.
- **A non-neural change to the same loop: go, for these rooms.** Solve the coarse part of the light on wall cells, and carry cell-sized moves through a small table instead of the full ray list. With one full gather per frame, it had lower doorway error than exact-3 with four, at about 3.6× the measured frame rate.

The live demo was not touched.

## Results in the doorway

The lamp moves 2/144 of the wall per frame for 48 frames, then jumps. All methods share rays (4,096 per patch), the starting frame, the guess rule and the display path. Error is the relative L2 difference on visible non-ceiling surfaces, against the converged solution of the same rays.

Rear lamp (seed 10138), 72 × 72 cells per wall, 44,544 patches:

| Method | Full gathers | Mean error | Max error | Error at the jump | GPU median | GPU p95 | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original NePT network | 2 | 0.487% | 3.03% | 29.9% | 13.0 ms | 30.6 ms | 61.8 |
| exact-3 | 2 | 0.560% | 3.38% | 33.5% | 13.7 ms | 33.3 ms | 61.6 |
| exact-3 | 3 | 0.239% | 1.96% | 15.6% | 21.2 ms | 43.1 ms | 40.1 |
| exact-3 | 4 | 0.106% | 1.20% | 7.2% | 28.4 ms | 56.7 ms | 33.1 |
| exact-3 | 6 | 0.018% | 0.20% | 1.4% | 42.8 ms | 100.2 ms | 19.6 |
| Per-patch network | 2 | 0.512% | 3.23% | 32.6% | 13.6 ms | 35.3 ms | 56.0 |
| Per-patch network | 3 | 0.181% | 1.56% | 14.0% | 23.2 ms | 52.3 ms | 37.9 |
| Per-patch network | 4 | 0.083% | 0.92% | 6.4% | 29.7 ms | 63.7 ms | 30.4 |
| Learned constants, no network | 3 | 0.213% | 1.90% | 15.2% | 21.0 ms | 42.8 ms | 42.4 |
| **Cells, stored inverse** (`cells_1`) | **1** | **0.053%** | **0.23%** | **2.2%** | **6.1 ms** | **19.9 ms** | **117.6** |
| Cells, no inverse (`cellmean4_1`) | 1 | 0.090% | 0.70% | 4.7% | 7.1 ms | 21.9 ms | 97.1 |
| Cells, then one full round (`cells_2`) | 2 | 0.014% | 0.06% | 0.5% | 11.3 ms | 31.0 ms | 64.4 |

`cells_1` against exact-3 with four gathers, which had higher error on all three scores in every case:

| Case | GPU median | GPU p95 | Measured FPS |
|---|---:|---:|---:|
| Rear lamp, 72 grid | 6.1 vs 28.4 ms (4.7×) | 2.8× | 117.6 vs 33.1 (3.6×) |
| Front lamp, 72 grid | 5.1 vs 28.8 ms (5.7×) | 3.0× | 124.8 vs 34.3 (3.6×) |
| Rear lamp, 144 grid | 48.6 vs 197.6 ms (4.1×) | 3.2× | 17.4 vs 4.8 (3.6×) |

To match the mean error of `cells_1`, exact-3 needs 5 gathers at the 72 grid and 6 at the 144 grid. With the front lamp, even 6 gathers left a higher maximum. The 5-gather version has not been timed cleanly. `python summary.py` prints every arm and both lamps.

**Timing conditions.** FPS is 1,000 divided by the mean time of 52 frames, including lamp update, solve, tone mapping and copy to the CPU, but no window. Methods alternated every frame, with scoring between timed frames, on an RTX Spark N1X, driver 621.47, PyTorch 2.15.0+cu135. Other programs, including a resident model server, held about 37 GB of GPU memory throughout. A repeat about five minutes later was 11 to 58% slower depending on the method, with `cells_1` again 4.7× faster than four-gather exact-3. Compare within a run, not across runs. A later continuous-loop run was spoiled by other load and low system memory. It is kept as `results/contended_*` and not used.

### Against independent path tracing

Relative linear image error against 8,192-path renders with the lamp at the same place, rear lamp, 72 grid. The floor is the converged patch solution, so it includes only patch size and ray sampling.

| Frame | Floor | exact-3, 4 gathers | Network, 4 | `cells_1` | `cells_2` |
|---|---:|---:|---:|---:|---:|
| 12, moving | 2.39% | 2.39% | 2.39% | 2.39% | 2.39% |
| 24, turning point | 1.92% | 1.92% | 1.92% | 1.92% | 1.92% |
| 25, after the turn | 1.96% | 2.29% | 2.16% | 2.01% | 1.96% |
| 49, lamp jump | 1.47% | 7.14% | 6.32% | 3.22% | 1.59% |

[Frames and 8× difference images](results/doorway_10138_72.png). During smooth motion all of these look the same. The jump is where the methods separate: exact-3 and the network leave the far room too bright.

## Why the network did not pay off

- **It improves each round only a little.** On 32 unseen random rooms, two rounds lowered the residual by 1.02 decades with exact-3, 1.05 with learned constants, 1.10 with the network and 2.27 with the coarse solve.
- **It is not undertrained in an obvious way.** From 400 to 1,300 updates, four-gather doorway error went from 0.083% to 0.081%. Doubling the width (3,755 parameters) gave 0.081% as well.
- **Averages do not say where light goes.** The network sees that one side of the doorway is too dark, but not how the two sides exchange light. The coarse solve has exactly that information, from the same rays.
- **On top of the coarse solve it adds almost nothing.** With two gathers, both have 0.018% mean error at the rear lamp and 0.020% against 0.019% at the front.
- **Break-even estimate.** Interpolating exact-3 error between whole gathers, the network saves about 0.1 to 0.35 of a gather and spends 0.7 ms per round at the 72 grid. That gives 0.87 to 1.06× exact-3's speed over seven comparisons. This is an interpolation, not a measured rate. Counting whole gathers only, exact-3 needs 4 to reach the network's 3-gather error, so at that one target the network was 1.2 to 1.3× faster.

## Method

Unknown `x` is reflected light per patch and color channel, `e` emission, `rho` albedo, `F` the average over a patch's fixed ray list.

```
r(x) = rho F(e + x) - x            residual, zero at the solution
A d  = d - rho F d                 one gather
r(x + sum a_i d_i) = r(x) - sum a_i A d_i
Phi(x) = sum r(x)^2 / rho          objective, separately per channel
```

**Each frame** starts from the previous two frames (`2 x1 - x2`, clamped) and spends one gather on `r`. Each round proposes `d`, gathers `A d` once, and minimises `Phi` exactly over three directions: `d`, the room-wide shape `rho/(1 - mean rho)`, and the last move. The images of the last two are already known. A channel whose measured `Phi` did not fall is rejected and left bit for bit as it was.

**Total gathers = 1 + full rounds.** The room-wide shape needs one more gather only when surfaces change.

**exact-3 is my reconstruction.** The original code was not in this repository, the sibling NePT folder or the project's threads. I took the three directions that NePT's network mixes, and the user's description: exact 3×3 math, one gather per round, one small setup gather. Here its proposal is `d = r`.

**Free bounce.** Showing `x + r` instead of `x` costs no gather because `r` is known. It helped exact-3 substantially, so the tables use it for exact-3 too. Rows without it are named `exact3_*`.

**Network.** 1,307 weights shared by all patches, channels and rounds. Inputs are the residual, previous residual and last move, each at the patch, its parent wall cell, neighbouring cells, a 3×3 cell group and, for the residual, the room, plus albedo terms and the round number. It has no position, patch or scene IDs. It outputs weights on those same fields, and starts out identical to exact-3.

**Training.** Mean log of `Phi` over three rounds on 160 random rooms, 18 × 18 patches per wall, 8 rooms with 6 lamp cases per update, Adam. No converged lighting was used. Starting states come from black or from unconverged exact-3 solves at earlier lamp positions. Rooms have up to four plinths and up to two partitions with random openings. No partition uses the test doorway's plane, and none of the three test layouts can occur.

**Cell table.** For each patch, count how many of its rays land in each of the 696 wall cells. A move that is constant per cell then has exactly the same `F d` from the table as from the ray list, up to float rounding, at 0.28 ms instead of 4.5 ms. `cells_1` proposes the exact solution of the cell-averaged system, runs it through the same 3×3 step, and shows the free bounce.

## Is there a true energy?

Only for perfect reciprocity. With equal patch areas and exact visibility, `F` is symmetric and `1/2 x'(1/rho - F)x - x'Fe` is positive definite with its minimum at the solution. A sampled ray list is not symmetric. In the test rooms `F` differs from its transpose by 10 to 14% in Frobenius norm at the 18 grid. The symmetrised energy stays positive definite, but its minimum lies about 0.45% from the actual solution, which is larger than the errors compared here ([numbers](results/reciprocity.json)).

`Phi` needs no reciprocity. Rows of `F` sum to one and albedo is below one, so `I - rho F` is invertible and `Phi` is a convex quadratic whose only zero is the solution.

## What is guaranteed

- **Inside a frame**, `Phi` never rises, for any proposal. Tests cover random, reversed, huge, zero, duplicate, infinite and NaN directions.
- **No fresh rays** enter a solve, and the gather count is asserted.
- **Clamping** negative light moves every patch closer to the nonnegative solution. It can still change `Phi`.
- **The free bounce** cannot raise the largest patch error by more than rounding, but its `Phi` is not measured during the frame.
- **The shown image** was therefore gathered again, for scoring only, in 52 frames per arm over five room and lamp combinations at the 36 grid. No image scored worse than its frame's starting guess, apart from one strict arm that exceeded it by 7 parts in a billion, which is rounding.

**Strict variant.** The direction is constrained before its gather, and each channel's step is cut at 0.995 of the way to the first negative patch. Any share of the step to an exact minimiser still lowers `Phi`. Nothing is clamped or added afterwards, so the shown image carries the measured `Phi`. It costs no extra gather.

| Strict arm | Full gathers | Mean error, rear / front | Jump error, rear / front |
|---|---:|---:|---:|
| exact-3 | 4 | 0.157 / 0.142% | 9.8 / 31.9% |
| Network | 4 | 0.122 / 0.111% | 8.7 / 26.0% |
| Cells | 1 | 5.2 / 21.5% | 8.8 / 143% |
| Cells, then one full round | 2 | 0.047 / 0.055% | 0.7 / 1.7% |

Strict cells with one gather is unusable, because it can never change detail inside a cell. If the shown image must carry the guarantee, use two gathers. Strict arms have not been timed cleanly.

## Setup costs

Measured one at a time on the quiet GPU ([72](results/setup_doorway_72.json), [144](results/setup_doorway_144.json)):

| Work | When | 72 grid | 144 grid |
|---|---|---:|---:|
| Trace the ray list | surfaces move | 31.0 ms | 145.6 ms |
| Room-wide shape gather | surfaces or albedo change | 4.6 ms | 39.4 ms |
| Cell table, for cell methods | surfaces move | 4.0 ms | 29.7 ms |
| Cell inverse, for `cells_*` | surfaces or albedo change | 15.1 ms | 39.8 ms |
| Sort the ray list | optional | 99.3 ms | 325.3 ms |
| Full gather, unsorted / sorted | every gather | 10.8 / 4.5 ms | 76.0 / 39.5 ms |

- All moving-lamp tables use sorted lists for every method. Sorting does not pay if surfaces move every frame.
- The table adds 62 MB at the 72 grid and 248 MB at the 144 grid. The ray lists take 730 MB and 2.9 GB.
- From black, rear lamp, 72 grid: `cells_1` reaches 2.0% error with one gather, exact-3 11.6% with four and 3.2% with six. A clean end-to-end time for this cold case is still missing.

## Limits

- Only small rooms with 696 or fewer wall cells, matte surfaces and one ceiling lamp. The dense inverse grows with the cube of the cell count, so a level like the shoothouse needs something else. `cellmean4_1` avoids the inverse at some cost in accuracy.
- Moving surfaces need a new ray list, which dominates every method.
- In the easier rooms, exact-3 with four gathers has lower error than `cells_1`: 0.003 against 0.025% (simple) and 0.008 against 0.027% (gallery, front lamp) at the 36 grid. Those rooms were not timed.
- The p95 times are about 2 to 3× the medians. The cause was not isolated.
- One training seed per network. One lamp path per room.
- The last full test run (13 passed) predates `Runtime.build_shape` and the sustained-timing script. A rerun is waiting for an exclusive machine slot.

## Reproduce

From this folder, with the Python environment described in the [research README](../README.md). Run one command at a time and close other GPU programs before timing.

```powershell
$py = "C:\path\to\python.exe"           # PyTorch with CUDA
& $py -m unittest -v test_patch         # about 35 s
& $py make_rooms.py 0 1                 # random rooms, 4.6 GB in cache/, ignored by git
& $py train.py --name net               # also: --kind linear, --coarse parent, --width 48, --updates 1300
& $py heldout.py --layout doorway --grid 72
& $py guarantee.py --layout doorway --seed 80722
& $py reciprocity.py
& $py setup_cost.py
& $py bench.py --grid 72 --speed 2 --pt
& $py bench.py --grid 72 --speed 2 --pt --seed 80722
& $py bench.py --grid 144 --speed 2 --pt
& $py sustained.py --seed 10138 --grid 72
& $py images.py 10138 72
& $py summary.py                        # tables from results/, no GPU
```

Included weights are in `weights/`, with their settings and validation scores.

| File | Contents |
|---|---|
| `core.py` | Solver, network, exact minimiser and coarse solve in plain PyTorch |
| `patch.cu`, `runtime.py` | CUDA version, one captured graph per method |
| `scenes.py`, `make_rooms.py`, `train.py` | Random rooms and training |
| `heldout.py`, `bench.py`, `sustained.py`, `setup_cost.py` | Error per gather, moving lamp, continuous timing, setup |
| `guarantee.py`, `reciprocity.py`, `test_patch.py` | Checks |

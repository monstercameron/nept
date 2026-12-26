# Can a sliding net of light samples follow a moving shadow?

**Status: stopped. Sliding cuts light error to about 0.29 of fixed points, but adding points
near edges does better with the same light samples.** The test splits were never opened, and
no network was trained.

A 48 x 48 net of light samples covers a plane. Its points may slide toward shadow
edges but keep their neighbours. We ask whether that gives a better picture than
fixed points, or than adding points near edges, for the same number of light samples.

An earlier test, supplied without code, reported 2.5% light error for fixed points,
4.5% for sliding with 5 steps per frame, 1.2% with 150 steps, and about 1.1% for
adding points with access to current light. We could not check those numbers. This
is a new benchmark, `slide2d-v1`; its errors are not comparable to them.

## Rules

- **Light samples.** Each method gets 2,304 light queries per frame. Every point
  costs one, including pilots, repeats and re-checks of old values. Unused queries
  do not carry over. The first frame gets no extra.
- **What a method knows.** Its own earlier samples and mesh, plus the queries it
  pays for this frame. It is never told the scene, the motion, or which old samples
  have become wrong. Methods that see free current light are marked privileged and
  are never ranked.
- **Mesh.** Every frame we check that triangles are positive, tile the plane exactly
  once and have no T-junctions. Fresh values are compared with the scene.
- **Picture.** Light is linear inside each triangle.

## Scenes

48 frames each; the first 8 are warm-up and events happen at frame 28. Shadows move
0.25 to 0.9 lattice cells per frame. Edges are hard, or blurred from about half a
cell at the base to three cells at the top. The blur is a formula based on distance
to the outline, not an integrated area light.

| Split | Shapes | Motion | Use |
|---|---|---|---|
| train | bottle, box, disc, wedge, ell | still, steady, accelerate, stop, reverse, vanish, appear | learned stage only |
| dev | same | same | tuning, audit |
| test_seen | same | same, new seeds | final |
| test_shape | goblet, star, fork, pair | same | final |
| test_motion | seen shapes | orbit, swing, dart | final |
| test_both | unseen shapes | orbit, swing, dart | final |

There are 52 test scenes, half with hard edges.

## Methods

| Name | Steps per frame | Solver |
|---|---:|---|
| `fixed` | 0 | regular lattice |
| `slide_plain_5`, `_40`, `_150` | 5, 40, 150 | point-by-point spring steps with momentum |
| `slide_multi_5` | 5 | conjugate gradients; dev picks a multiscale or a point-by-point preconditioner |
| `slide_predict_5` | 5 | multiscale, with the target moved by the shift seen between the last two frames |
| `slide_predict_40` | 40 | the same, nearly solved |
| `slide_current_5`, `_40` | 5, 40 | privileged: the target comes from current light |
| `fixed_64`, `fixed_96` | 0 | reference points for denser lattices, over the sample limit |

The target is the steepness of the previous frame's own picture on a 96 x 96 grid.
Steep places get stiffer springs, which draws points in. All samples are then taken
at the new positions, so sliding needs no pilots and shows no old light. Its delay is
in where the points are, not in the light they carry.

One guard serves every sliding method. A move that would flip a triangle, make it
thinner than 4% of a cell, or stretch an edge past four cells is halved up to six
times, then dropped, only for the points involved.

## Measurements

The primary number is `rel_l1`: summed absolute light error divided by summed true
light, averaged over frames 8 to 47 and then over scenes. We also record error within
1.5 cells of the outline, error where the shadow passed in the last four frames,
error in the frame-to-frame change, and frames to settle after an event.

Lag is measured twice. Image lag is the past moment the picture most resembles.
Placement lag is the moment the points would suit best if given that moment's light.
A negative placement lag means the points lead the shadow. Placement lag is not read
for `appear` and `vanish`: an empty field is easy to draw, so it wins for the wrong
reason. Those scenes are judged by the error in the six frames from the event on.

**Scoring pixels.** All dev and test comparisons use 457 x 457 pixels for every method,
including the denser fixed grids. We fixed this before the combined comparison. The
adding-points study found that 256 and 384 pixel centres line up with its lattices, so
the score reads samples back and misstates the error between them. 457 is prime and
agreed with 1,423 pixels within 1% there. Sliding scores barely depend on the pixel
count. Sliding was tuned at 256 pixels and adding points at 457; neither was retuned.
`bench.py` keeps its 384 default, and `run.py` passes 457 and includes it in the hash.

Time excludes light queries, which are timed separately. It is NumPy on a CPU, so it
only supports comparisons between these methods.

**Does spring energy track light error?** The audit records both after each step, for
the same net. It repeats the energy with a target from current light. If energy falls
while error rises only with the old target, the target is stale. If it happens with
the current target too, the springs favour the wrong placement.

## Decisions, fixed before any run

Ratios are mean errors over the paired test scenes, with 95% intervals from
resampling scenes. The main comparison is on moving scenes with hard edges.

1. **Is there room?** Continue only if `slide_predict_40` or `slide_plain_150` has at
   most 0.75 of the fixed error, and the interval stays below 1.
2. **Does it beat adding points?** Stop if the best causal sliding method, at any step
   count, is no better than the causal adding-points method at 2,304 queries.
   The rival is `adaptive_reuse`, named by the adding-points study before this
   comparison. `adaptive_history`, which like sliding places all points before seeing
   current light, is reported separately. The privileged version is never ranked.
3. **Is a learned solver needed?** Train one only if `slide_predict_5` has at least
   1.10 times the error of the best causal sliding method, or if the audit shows the
   last step at least 10% worse than the best step. Decide this on dev, not on test.
4. **Final rule for a learned solver.** It must beat fixed points, `slide_predict_5`
   and causal adding points with 5 steps and the same queries, and each interval must
   stay below 1.

`slide_current_*` may beat all of these and still prove nothing about a usable method.

## Verdict: adding points beats sliding

The combined run used 28 dev scenes that no sliding or adding-points setting was tuned
on. Every method had 2,304 queries per frame and was scored at 457 x 457 pixels.

| Method | Light error, all | Hard, moving | Ratio to fixed, all | Query calls per frame | Time per frame |
|---|---:|---:|---:|---:|---:|
| `fixed` | 0.608% | 0.786% | 1.00 | 1 | 0.0 ms |
| `slide_multi_5` | 0.202% | 0.279% | 0.33 | 1 | 8.2 ms |
| `slide_predict_5` | 0.173% | 0.236% | 0.29 | 1 | 12.8 ms |
| `slide_predict_40`, best causal net | 0.167% | 0.226% | 0.27 | 1 | 91.2 ms |
| `adaptive_history` | 0.135% | 0.186% | 0.22 | 1 | 44.3 ms |
| `adaptive_reuse`, the rival | 0.117% | 0.160% | 0.19 | 9.9 | 19.2 ms |

Paired error ratios with 95% intervals. Above 1, sliding is worse.

| Sliding method | Against | Hard, moving | All | Scenes sliding wins |
|---|---|---:|---:|---:|
| `slide_predict_5` | `adaptive_reuse` | 1.48 [1.37, 1.61] | 1.48 [1.41, 1.56] | 0 of 28 |
| `slide_predict_40` | `adaptive_reuse` | 1.42 [1.33, 1.52] | 1.43 [1.37, 1.49] | 0 of 28 |
| `slide_predict_5` | `adaptive_history` | 1.27 [1.19, 1.35] | 1.28 [1.22, 1.34] | 0 of 28 |
| `slide_predict_40` | `adaptive_history` | 1.21 [1.14, 1.29] | 1.24 [1.18, 1.29] | 1 of 28 |

- **Decision 2 says stop.** The best causal net has 43% more error than the rival. The
  test splits were not opened.
- **The rival does not win just by looking at the current frame.** `adaptive_history`
  places every point before seeing current light, as the nets do, and still wins.
- **A better solver would not be enough for this spring target.** A net that sees free
  current light reaches 0.173%, still behind `adaptive_history`. Another placement
  target was not tried as a causal method.
- **Sliding's remaining advantages are small.** It keeps its triangles, asks for light
  once per frame, and `slide_predict_5` takes less time than `adaptive_reuse`. Times are
  medians over two scenes on one CPU thread, without light queries. They say nothing
  about a GPU, where about ten dependent query calls may cost more.

Error in the six frames from each event, four scenes per event:

| Method | stop | reverse | appear | vanish |
|---|---:|---:|---:|---:|
| `slide_predict_5` | 0.261% | 0.286% | 0.444% | 0.015% |
| `adaptive_history` | 0.186% | 0.212% | 0.323% | 0.017% |
| `adaptive_reuse` | 0.159% | 0.143% | 0.165% | 0.013% |

Full tables, including privileged methods and ablations, are in
[results/dev-report.md](results/dev-report.md).

## Earlier dev results, on the tuning scenes

Tuning scenes 0 to 13, 2,304 queries per frame. Mean light error, with the ratio to
fixed points in brackets. The first five rows after `fixed` are each the best of 12
settings on these same scenes, so they are optimistic. No timing has been measured.

| Method | Hard, moving | Penumbra, moving | Still | All |
|---|---:|---:|---:|---:|
| `fixed` | 0.793% | 0.410% | 0.519% | 0.590% |
| `slide_plain_5` | 0.449% (0.57) | 0.219% (0.53) | 0.218% (0.42) | 0.318% (0.54) |
| `slide_plain_40` | 0.308% (0.39) | 0.149% (0.36) | 0.155% (0.30) | 0.218% (0.37) |
| `slide_plain_150` | 0.298% (0.38) | 0.145% (0.35) | 0.155% (0.30) | 0.212% (0.36) |
| `slide_multi_5` | 0.290% (0.37) | 0.140% (0.34) | 0.155% (0.30) | 0.206% (0.35) |
| `slide_predict_5` | 0.240% (0.30) | 0.121% (0.30) | 0.140% (0.27) | 0.175% (0.30) |
| `slide_predict_40` | 0.232% (0.29) | 0.117% (0.28) | 0.138% (0.27) | 0.169% (0.29) |
| `slide_current_40`, sees current light | 0.231% (0.29) | 0.116% (0.28) | 0.136% (0.26) | 0.168% (0.28) |
| `fixed_96`, 4 times the queries | 0.391% (0.49) | 0.133% (0.32) | 0.208% (0.40) | 0.254% (0.43) |

- **Sliding has room.** Decision 1 passes on dev.
- **The rival was still open at this point.** The verdict above settles decision 2.
- **A learned solver is not justified.** `slide_predict_5` is 3.4% worse than the best
  causal method, and decision 3 asked for 10%. Five classical steps with a predicted
  target nearly match a net placed with current light.
- **The tuning grid may be too small.** The best contrast was the highest offered, 16.

**Spring energy is a poor guide to light error.** Over 56 audited frames per method,
the median rank correlation across steps was -0.43 for `slide_plain_150` and -0.12 for
`slide_predict_40`. A useful guide would be near +1. A target from current light did
not repair it (-0.31 and -0.22). More steps still reduced light error on average. The
energy can rise on the way to the solved net because stiffness changes as points move.
The last step was typically 2 to 3% worse than the best one.

**Placing points directly on image error is precise but brittle.** `headroom.py direct`
searches point positions against the light of one frame, which it is allowed to see.
Eight scenes, one frame each, 400 rounds. The same net is then scored on later frames
without moving.

| Edges | Net | Same frame | 1 frame later | 2 frames later |
|---|---|---:|---:|---:|
| hard | fixed | 0.991% | 0.983% | 0.986% |
| hard | springs | 0.303% | 0.379% | 0.718% |
| hard | direct, started from springs | 0.069% | 0.840% | 0.852% |
| penumbra | fixed | 0.538% | 0.550% | 0.535% |
| penumbra | springs | 0.147% | 0.190% | 0.322% |
| penumbra | direct, started from springs | 0.044% | 0.578% | 0.774% |

The spring target limits accuracy more than the solver does. A learned placement would
have to be trained on the next frame's light from past samples; trained on the current
frame, it would likely learn these brittle nets. We did not test whether moving a direct
net along with the shadow keeps its gain.

Scoring at 384 and at 1,152 pixels agreed to within 0.5% of the error on four scenes.

## Learned stage, only if the gates pass

Not written, because decision 2 failed. The plan was: a small network with coarse levels takes the force, the
last force, the last move, the last two sets of samples and the target at each point.
It proposes a change to the force plus one step length for the net. It runs 5 times
per frame and uses the same guard.

The loss is light error on the train split. A hard shadow gives no slope with respect
to point position, so training light is blurred, starting near half a cell and
shrinking; scoring always uses the real edge. Training queries are reported. Test
splits stay closed until settings are frozen. If they have already been used for the
classical methods, the learned stage gets new seeds.

## Limits

One flat receiver, one shadow, no noise, no texture and no surface curvature. The
shadow is a moving outline, not a projection of a 3D object. Success here would
justify a test in a room and nothing more.

## Running

Python with NumPy, from this folder. Tests first.

```
python -m unittest test_bench test_sliding
python run.py tune           # dev scenes 0 to 13
python run.py choose
python run.py resolution
python run.py dev            # dev scenes 14 to 41, not used for tuning
python run.py audit
python run.py report dev
python run.py test --extra adaptive:make_methods    # once, settings frozen
python run.py time --extra adaptive:make_methods    # nothing else running
python run.py report test --extra adaptive:make_methods
```

Sweeps use up to 8 worker processes and join them before returning. Finished tasks are
kept in `scratch/partial`, so a stopped sweep resumes. The adding-points module lives in
`research/sliding_control` on branch `research/opus-gradient`.

`--extra` takes any module with a function that returns a list of methods. The
module may sit in a folder named in `PYTHONPATH`. Results carry a hash of the code
that made them, including the module and its `<module>_tuned.json`, and `report`
refuses a mixture.

## Method interface

```python
class Method:
    name: str
    privileged: bool
    def reset(self, info): ...          # info.frames, info.budget, info.cell
    def step(self, frame, meter):       # meter.query(xy, tag) -> light now
        return bench.Frame(xy, tri, values, age, info)
```

`xy` is `(n, 2)` in the unit square, `tri` is `(m, 3)` counter-clockwise. `age` counts
frames since each value was queried at that position; -1 marks an estimated value.

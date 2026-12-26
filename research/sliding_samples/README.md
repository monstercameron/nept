# Can a sliding net of light samples follow a moving shadow?

**Status: dev tuning and audit are done; the comparison with adding points and all test
splits are still to run.** Results so far are in `results/`; a write-up follows.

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
A negative placement lag means the points lead the shadow.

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
3. **Is a learned solver needed?** Train one only if `slide_predict_5` has at least
   1.10 times the error of the best causal sliding method, or if the audit shows the
   last step at least 10% worse than the best step. Decide this on dev, not on test.
4. **Final rule for a learned solver.** It must beat fixed points, `slide_predict_5`
   and causal adding points with 5 steps and the same queries, and each interval must
   stay below 1.

`slide_current_*` may beat all of these and still prove nothing about a usable method.

## Learned stage, only if the gates pass

Not written yet. The plan: a small network with coarse levels takes the force, the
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

Sweeps use up to 8 worker processes and join them before returning.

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

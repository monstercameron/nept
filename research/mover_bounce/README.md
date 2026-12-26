# Mover bounce · offline reference and rivals

**Result, 26 December 2026: no-go for the proposed network.** A stored ceiling field that cannot see props fails the 15% parity gate before any network is involved. Its typical error is **19.4%** against the settled renderer with all lamps on, and 19.3% at a second pose. No network was trained, no grid was baked, and the renderer is unchanged.

The four files named in the handoff (`load.py`, `teach.c`, `learn.py`, `bounce-net.json`) were not found on this machine. **This is an independent equivalent, not those files.** Tested on renderer revision `ec136df`. The parent protocol is `research/MOVER_BOUNCE.md` on `main`.

## Results

All 18,403 rigid mover vertices, linear RGB, native WebGPU. `main` has since changed `transport.wgsl` for airborne debris and smoke. By source review the vertex transport tested here is unchanged; it was not rerun. Cells are pooled relative RMS / median per-vertex error in percent. Vertices darker than 1% of the RMS level stay in the RMS and are left out of the median. Pose A is clock 2, pose B is clock 17.

**The reference matches the renderer.**

| Check, pose A | Result |
| --- | ---: |
| Unit field on every link, live ÷ reference (median) | 1.0000 |
| Lamp light at static vertices, all on | 1.4 / 0.1 |
| Settled bounce, all on | 5.9 / 6.0 |
| Settled bounce, one circuit on (three circuits) | 4.9–6.7 / 9.3–10.8 |
| Two halves of the live average, all on (noise) | 9.2 / 9.3 |

**The stored field does not match it.** "Room" is the exact answer for a scene without props, so a network or grid that copied this teacher perfectly would still make these errors.

| Stored field against the live ceiling bounce | Pose A | Pose B |
| --- | ---: | ---: |
| **Room, fixed strip roles, all on (the gate)** | **76.1 / 19.4** | **69.2 / 19.3** |
| Same, one circuit on (2, 5, 6) | 75–94 / 32–41 | 75–92 / 32–40 |
| Handoff lamp rule with the live gain | 77.4 / 27.4 | 71.2 / 27.8 |
| Handoff lamp rule and handoff gain | 82.2 / 51.3 | 77.0 / 51.3 |

**Why it fails.** Each row changes only what the last bounce can see, all lamps on, with live noise removed.

| Final gather | Pose A | Pose B |
| --- | ---: | ---: |
| Everything visible, repeated with new rays (noise) | 5.2 / 5.0 | 5.7 / 5.0 |
| Own object visible, other props ignored | 38.6 / 7.4 | 47.9 / 7.3 |
| Every prop ignored | 77.9 / 12.1 | 66.2 / 11.9 |
| Every prop ignored, in a room solved without props | 79.4 / 17.6 | 69.5 / 17.6 |

About 20% of rays from a mover vertex hit a prop, and 12.6% hit the object itself. The rest of the loss comes from shadows and bounce that props put on the room.

- **The median understates the damage.** One vertex in twenty is off by more than 150%.
- **The verdict depends on the yardstick, but only for the median.** Teaching without fabric is part of the plan. Putting rest-pose fabric back and removing live noise gives 12.7% and 12.9%, under the gate. RMS stays at 76% and 69%.
- **Hanging discs do best.** Kinds 15 and 16 have 6–7% typical error. Bottles (1–4) have 16–23% and stacked crates (11) about 29%.
- **Strip roles matter.** Fixing each strip's role to its all-on assignment cut typical error from 27.4% to 19.4%.

## Decision

**Do not train or integrate this network, and do not bake the grid as a replacement.** Trained on this teacher, both store the same function of position, normal and switches, so both inherit this error. This tests one prop-blind teacher. It sets no limit for estimators that are told about nearby props. The handoff's 17.8 / 7.8 result measured how well a net copies a room without props. It did not test movers in the real scene.

This does not show that the live solver is better in the first frames after a move. [AFTERMATH.md](AFTERMATH.md) measures those frames: the live solver is clearly wrong just after most props move, and a classical 24-ray refresh is enough for crates and thrown props. With 69–76% settled RMS error, a stored field could only meet the one-third improvement rule across all movers if the live error exceeded roughly 104–114%. Single props vary widely.

A follow-up would need a new protocol. The evidence points to a stored room field plus each object's own visibility, which moves rigidly with the object. Even with an exact room field, that version still has 39–48% RMS error.

## Approach

The reference runs the renderer's own shader functions instead of copying them into C. `gpu.mjs` opens the production renderer in native Dawn, takes its assembled WGSL and GPU buffers, and appends `teach.wgsl`. Rays, paint, link rounding, strip spectrum, falloff and practical lamps are therefore the shipped code.

1. Compute shadowed light from each lamp at every static vertex.
2. Iterate the bounce between vertices, 12 burn-in rounds then an average of 64. The live solver should settle to the same fixed point.
3. Gather once from that field at any position and normal.

`teachTrace` is a separate path tracer that lights true hit points. It shows how much the vertex interpolation matters.

## Findings from the source

- **The gain is doubled.** `exchange` adds two links per pair and divides by the number of pairs. One ray therefore carries 2 × 0.462416 = **0.924832**, on every bounce. Applying 0.462416 per path, as the handoff says, gives half the first bounce and a quarter of the second. A final rescale cannot fix that. Both settings exist: `live` and `handoff`.
- **Lamps do not simply add.** The nearest *live* strip gets special treatment, so its role moves when a circuit is cut. On up-facing surfaces below 2 m it uses `keyPower / (0.36 + d²)` with a clamp at 5. Others use `stripPower / (0.24 + d²)`. At floor distance (d² ≈ 15.6) the key version is about 12% dimmer. The clamp at 5 applies to one lamp, so it does not break addition. The link cap at 2 does. The direct cap at 12 only limits the other strips on ordinary surfaces, because `gather` swaps the clamped primary estimate for an unclamped average.
- **A better additive basis.** `nearest` fixes each strip's role to its all-on assignment. It matches the all-on renderer apart from the two caps, and still adds. `plain` is the handoff's rule.
- **Practical lamps are inside `newIndirect`.** Replacing that value would delete their bounce from props. A runtime version must keep them separately. Static surfaces also read mover values back through `previousIndirect`.
- **Banners are not movers.** The exporter gives all 2,688 fabric vertices group 1. The rule `1 < id < groups.length` skips them. `gather` does read their deformed positions. Selecting them needs the vertex range from `banner-mesh.js`.
- **"Static group only" includes rest-pose fabric.** Teaching here removes it. Parity against the full scene keeps it.
- **Debris has no vertices.** Shards, casings and grenades are effect quads, so a vertex pass cannot reach them. At `ec136df` they borrow light from the pixel behind them. Since `6674975` on `main` they are lit at their own world position.
- **The gun is group 0**, skinned in `gather` and absent from the BVH. It stays out of scope.
- **18,403 mover vertices is correct** for the shipped mesh. Splitting chains into sections changes their group IDs, not the count. Panels and refinement only add static vertices.
- **Skipping `exchange` saves no rays.** They are cast in `gather`.

## Reproduce

Needs `npm ci` at the repository root and Python with NumPy. Raw arrays go to the ignored `scratch/`. Scores and settings are in [`results/`](results/).

```sh
cd research/mover_bounce
node --test test_sources.test.mjs
python -B -m unittest -v test_mover
node parity.mjs p2                                  # pose A, all parts
python score.py p2
node parity.mjs p3 live,reference,blindness 17      # pose B
python score.py p3
```

Each parity command took under a minute here. All 11 CPU tests pass. `data.mjs` and `learn.py` implement baking, fixed-step mixed training, stored points and the six-direction grid. Their maths has unit tests, but **neither has been run on real data**.

A first run, `p1`, clamped the primary strip at 12 and missed the live lamp light by 7.6% RMS at static vertices. That was a mistake in the reference, and it was fixed before `p2`.

## Limits

- Two resting poses, without physics or moving fabric. Both keep the loose props in place, so they are not independent scenes. The displaced crate, flicker, switching and frame-time tests are not written yet. Nor is the "same time, more rays" rival.
- The reference shares the renderer's shader, so it cannot catch an error in that shader. It tests convergence and the assumptions listed above.
- Subtracting a lamps-off solve from the live field leaves a small error wherever a cap was active.
- The original dim-lamp loss was not described. Here each lamp's squared error is divided by its brightness squared plus a floor. The brightness comes from the other half of the paths, so noise cannot bias its own weight.
- Points count as open air if fewer than 2% of rays escape and under 25% hit back faces. This assumes consistent winding in the mesh. Check the acceptance rate in `a1.json`.

# Mover bounce · offline reference and rivals

**Status, 26 December 2026.** Code and source review only. Nothing here has been compiled or run, so there are no results. The renderer is unchanged. The parent protocol is `research/MOVER_BOUNCE.md`.

The four files named in the handoff (`load.py`, `teach.c`, `learn.py`, `bounce-net.json`) were not found on this machine. **This is an independent equivalent, not those files.** Its numbers will not reproduce the handoff's table.

## Approach

The reference runs the renderer's own shader functions instead of copying them into C. `gpu.mjs` opens the production renderer in native Dawn, takes its assembled WGSL and GPU buffers, and appends `teach.wgsl`. Rays, paint, link rounding, strip spectrum, falloff and practical lamps are therefore the shipped code.

1. Compute shadowed light from each lamp at every static vertex.
2. Iterate the bounce between vertices, 12 burn-in rounds then an average of 64. The live solver should settle to the same fixed point.
3. Gather once from that field at any position and normal.

`teachTrace` is a separate path tracer that lights true hit points. It shows how much the vertex interpolation matters.

## Findings from the source

- **The gain is doubled.** `exchange` adds two links per pair and divides by the number of pairs. One ray therefore carries 2 × 0.462416 = **0.924832**, on every bounce. Applying 0.462416 per path, as the handoff says, gives half the first bounce and a quarter of the second. A final rescale cannot fix that. Both settings exist: `live` and `handoff`.
- **Lamps do not simply add.** The nearest *live* strip gets special treatment, so its role moves when a circuit is cut. On up-facing surfaces below 2 m it uses `keyPower / (0.36 + d²)` with a clamp at 5. Others use `stripPower / (0.24 + d²)`. At floor distance (d² ≈ 15.6) the key version is about 12% dimmer. The clamp at 5 applies to one lamp, so it does not break addition. The caps at 12 and 2 do.
- **A better additive basis.** `nearest` fixes each strip's role to its all-on assignment. It matches the all-on renderer apart from the two caps, and still adds. `plain` is the handoff's rule. Test both.
- **Practical lamps are inside `newIndirect`.** Replacing that value would delete their bounce from props. A runtime version must keep them separately. Static surfaces also read mover values back through `previousIndirect`.
- **Banners are not movers.** The exporter gives all 2,688 fabric vertices group 1. The rule `1 < id < groups.length` skips them. `gather` does read their deformed positions. Selecting them needs the vertex range from `banner-mesh.js`.
- **"Static group only" includes rest-pose fabric.** Teaching here removes it. Parity against the full scene keeps it.
- **Debris has no vertices.** Shards, casings and grenades are effect quads. They borrow light from the pixel behind them. A vertex pass cannot reach them.
- **The gun is group 0**, skinned in `gather` and absent from the BVH. It stays out of scope.
- **18,403 mover vertices is correct** for the shipped mesh. Splitting chains into sections changes their group IDs, not the count. Panels and refinement only add static vertices.
- **Skipping `exchange` saves no rays.** They are cast in `gather`.

## Run order

Needs `node_modules` (none in this checkout) and Python with NumPy. No PyTorch. Outputs go to the ignored `scratch/`.

```sh
npm ci                                              # repository root
cd research/mover_bounce
node --test test_sources.test.mjs
python -B -m unittest -v test_mover
node parity.mjs p1 constant,direct                  # normalization and lamp light first
python score.py p1
node parity.mjs p1 live,reference,trace             # settled field at all mover vertices
python score.py p1
```

Stop if the `room-nearest` teacher has more than about 15% typical error with all lamps on. The score separates sampling noise, caps, strip roles, missing props and fabric. After it passes:

```sh
node data.mjs d1                                    # 100,000 points plus the 32 × 8 × 64 grid
python learn.py d1 mixed-dim-1 --arm mixed-dim --seed 1
python learn.py d1 grid --arm grid
python learn.py d1 stored --arm stored
python score.py p1 --net d1/mixed-dim-1-net.json --grid d1/grid.bin
```

Repeat training for seeds 1 to 3 and arms `surface`, `air`, `mixed` and `mixed-dim`. Each run takes a fixed number of steps.

## Limits

- `parity.mjs` uses one pose, without physics or moving fabric. The displaced crate, flicker, switching and frame-time tests are not written yet. Nor is the "same time, more rays" rival.
- The reference shares the renderer's shader, so it cannot catch an error in that shader. It tests convergence and the assumptions listed above.
- Subtracting a lamps-off solve from the live field leaves a small error wherever a cap was active.
- The original dim-lamp loss was not described. Here each lamp's squared error is divided by its brightness squared plus a floor. The brightness comes from the other half of the paths, so noise cannot bias its own weight.
- Points count as open air if fewer than 2% of rays escape and under 25% hit back faces. This assumes consistent winding in the mesh. Check the acceptance rate in `a1.json`.

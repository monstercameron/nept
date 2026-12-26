# How wrong is the live solver right after something changes?

**Plan, registered 26 December 2026 before any of these runs.** Follow-up to the [parity gate](README.md). No training, no baked fields, no production edits.

**Question.** Is the live ceiling bounce wrong enough in the first frames after a move or a switch to justify correcting it? If so, does a simple ray refresh already fix it?

## Events

| Family | Event | Scored receivers |
| --- | --- | --- |
| Crate | Group 26 jumps (−2, 0, 2) m, 2.83 m, as in the mixer study | the crate |
| Crate | The same jump in reverse | the crate |
| Crate | Top stacked crate (group 23) jumps to the floor, 2.81 m | the crate |
| Flight | Bottle (group 8) thrown at 4.1 m/s with spin | the bottle |
| Flight | Can (group 30) thrown at 3.5 m/s with spin | the can |
| Machinery | Belt, wheel and rails start moving and disc 55 swings at 3 rad/s | disc, wheel, belt props |
| Switch | Circuit 2 cut, circuit 5 cut, then a full blackout, each from all on | rigid props in view |

Moving events change pose for 12 frames at 60 Hz, then hold. Everything else is frozen, without physics or moving fabric.

## Arms

- **Live.** The production solver.
- **Refresh 4.** Moved objects cast 4 new rays per vertex and drop their old bounce at once. Teleports do this on frame 1, moving objects on every frame of motion.
- **Refresh 24.** The same with 24 rays, the full link store.
- **Resident.** The paired control. The object was at the destination, or the circuit was already off, for the whole warm-up. Same vertices, same reference, same sampling phase. For moving events it holds the frame-4 pose. Its error is what the live solver has when nothing happened.
- **Room field.** The earlier prop-blind teacher, at the same vertices, for scale. It is one teacher. It says nothing about estimators that receive information about props.

Each sequence settles for 240 frames plus 0, 4, 7 or 11. These four phases change which vertices are due for an update and which rays they hold. Rays are otherwise fixed by vertex number.

> **Amendment, after the first crate run (tag `m1`) and before any other family.** The four phases reused the same rays in the 24-ray arm, so their spread understated sampling luck. All families, crates included, now use eight replicates (tag `m2`). Each has its own warm-up phase and ray offset. Replicate 0 is the exact production sequence. The arms, scores and decision rules are unchanged. The `m1` scores are kept.

## Measurement

- **Signal.** Raw `newIndirect`, with practical lamps muted inside the links, so ceiling bounce is isolated with unchanged rays. The full signal with practicals is scored separately.
- **Reference.** A dense solve of the full scene at every scored pose, live strip roles and both caps, with 512 rays per vertex after burn-in, then 4,096 paths per receiver. Two halves give its own noise.
- **Frames.** 1, 2, 3, 4, 12 and 240.
- **Primary score.** Pooled RMS over frames 1–4: the root of summed squared RGB error over summed squared reference, per event and phase. Events average equally within a family.
- **Visible vertices.** Front-facing and unoccluded from a fixed camera per event. This is primary. All vertices of the object are also reported.
- **Secondary.** The same after the renderer's one-ring filter, and the error as a share of all diffuse light at those vertices.
- **Witnesses.** Visible static vertices within 1 m of the old spot and of the new spot, and over 3 m away.
- **Blackout.** The reference is zero, so error is given relative to the bounce before the cut.

## Decision rules

1. **There is a problem** in a family if live error on frames 1–4 is at least 1.5 times the resident error. Below that, even settled quality could not deliver the protocol's one-third improvement.
2. **A classical fix is enough** if either refresh arm cuts live error by at least one third. Then no learned correction is justified for that family.
3. **A learned correction stays open** only if rule 1 holds and rule 2 fails.
4. The raw and filtered signals must agree. If they do not, the family is undecided.

Before scoring, the patched shader with its switch off must reproduce production output exactly.

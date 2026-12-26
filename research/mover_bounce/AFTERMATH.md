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

## Status: partial, stopped for memory

Only the crate family has data. Free memory on the test machine fell below the 4 GB limit, and as low as 0.05 GB, because of other programs. **Flight, machinery, switch and blackout have not run. The full signal with practicals has not run either. No verdict on the live solver yet.**

Tested on the renderer at `ec136df`. With its switches off, the patched shader matched production exactly in all six frames read.

Pooled error over frames 1–4, raw ceiling bounce, 11 or 12 visible crate vertices, as a mean with the range over replicates:

| Event | Replicates | Live | Refresh 4 | Refresh 24 | Resident control | Room field |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `crate-out` | 8, independent rays (`m2`) | 49.8% (30–98) | 70.2% (39–144) | 27.0% (21–39) | 24.7% (10–54) | 18.5% |
| `crate-back` | 4, shared rays (`m1`) | 70.9% (59–83) | 57.9% (55–59) | 26.0% (25–27) | 15.8% (16–16) | 26.8% |
| `crate-drop` | 4, shared rays (`m1`) | 94.2% (25–187) | 253.6% (236–264) | 46.6% (46–47) | 19.8% (20–20) | 15.3% |

The narrow `m1` ranges reflect reused rays, not certainty.

- **Provisional: crates have a real early error.** Live error is 2.0 to 4.8 times the resident control. `crate-out` was also 1.5 times *better* than its control in `m1`, so sampling luck is large on a single crate.
- **Provisional: 24 new rays are enough by rule 2.** They cut live error by 46% to 63%. Four new rays did worse than doing nothing in two of three events.
- **Little of the light is involved.** Ceiling bounce was 3% to 5% of the diffuse light on these visible faces, so a 50% error in it is roughly 2% of the total.
- **The floor goes stale too.** Within 1 m of the old spot, live error was 131% in `crate-out` and 287% in `crate-back`, against 31% and 71% for the control. Refreshing the moved crate does nothing for it.
- **The room field did well here.** On these jumped crates, the exact prop-blind answer beat the live solver early. It is one ideal teacher, not a trained network, and it failed the settled test over all movers.

To finish, run one job at a time with over 4.5 GB free, in this order: `crate-back`, `crate-drop`, `bottle`, `can`, `disc`, `wheel`, `belt`, `cut-2`, `cut-5`, `blackout`, `total-crate-out`, `total-bottle`, `total-cut-2`, `total-blackout`. Then score.

```sh
node aftermath.mjs m2 crate-back
python aftermath_score.py m2
```

## Follow-up plan: refresh the floor too

**Written 26 December 2026, after the registered scores were seen and before this run.** It is post hoc, covers one event and sits outside the decision rules. It cannot change their outcome.

**Question.** Refreshing only the moved crate leaves the floor stale. Does one refresh of the crate and the static surfaces near it fix both?

- **Event.** `crate-out`, with the same eight replicates, reference, camera and arms (tag `f1`).
- **New arm, near 24.** On frame 1 only, the crate and every static vertex within 1 m of its old or new center cast 24 new rays and drop their old bounce.
- **Receivers.** The crate, the floor at both spots and the far room, as before. A ring 1 to 2 m from the spots is added, because the new arm does not refresh it.
- **Frames.** The registered ones plus 30, 60 and 120, to show how long the error lasts.
- **It works here if** pooled error over frames 1–4 falls by at least one third against live at the crate, the old spot and the new spot, in both signals, and the far room moves by less than one point.
- **Cost** is given as vertices and rays against an ordinary frame, not as time.

The patched shader must again match production exactly with its switches off.

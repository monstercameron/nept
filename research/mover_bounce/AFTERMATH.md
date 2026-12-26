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

## Results

All registered events ran on 26 December 2026 with eight replicates (tag `m2`), on the renderer at `ec136df`. With its switches off, the patched shader matched production exactly in all six frames read. Scores are in [m2-scores.json](results/m2-scores.json).

**The live solver is clearly wrong just after a crate, bottle, can or disc moves. One classical refresh with 24 rays removes a third to a half of that error, so these results do not justify a learned correction for them.**

Pooled error over frames 1–4, raw ceiling bounce, visible vertices, as a mean with the range over replicates:

| Event | Live | Refresh 4 | Refresh 24 | Resident control | Room field |
| --- | ---: | ---: | ---: | ---: | ---: |
| `crate-out` | 49.8% (30–98) | 70.2% | 27.0% (21–39) | 24.7% (10–54) | 18.5% |
| `crate-back` | 46.3% (36–59) | 57.4% | 30.7% (21–41) | 20.4% (15–44) | 26.8% |
| `crate-drop` | 53.3% (26–187) | 69.0% | 34.5% (20–56) | 23.8% (18–37) | 15.3% |
| `bottle` | 70.8% (69–72) | 58.7% | 33.8% (29–37) | 16.2% (14–18) | 14.7% |
| `can` | 63.5% (61–67) | 67.5% | 27.6% (21–32) | 23.2% (19–29) | 11.2% |
| `disc` | 66.4% (44–102) | 96.2% | 34.0% (31–36) | 20.8% (18–26) | 5.6% |
| `wheel` | 15.6% (15–16) | 59.3% | 23.0% (22–24) | 15.8% (15–17) | 21.8% |
| `belt` | 26.2% (24–28) | 97.3% | 36.4% (34–40) | 26.0% (24–27) | 30.5% |
| `cut-2` | 34.3% (34–35) | not run | not run | 24.1% (24–25) | 51.2% |
| `cut-5` | 32.4% (32–33) | not run | not run | 22.7% (22–23) | 41.3% |
| `blackout` | 0 | not run | not run | 0 | not scored |

### Registered decisions

| Family | Live ÷ resident, raw / filtered | Best refresh cuts live error by, raw / filtered | Outcome |
| --- | ---: | ---: | --- |
| Crate | 2.2 / 2.1 | 38% / 37% | Problem. A classical fix is enough |
| Flight | 3.4 / 5.6 | 54% / 63% | Problem. A classical fix is enough |
| Machinery | 1.7 / 1.5 | 14% / 14% | Problem. **A learned correction formally stays open** |
| Switch | 1.4 / 1.2 | not run | No problem by rule 1 |

**The machinery outcome comes from averaging three unlike events.** The wheel and belt have no early error above their controls, and refreshing them makes them worse. The disc does have one, at 3.2 times its control, and 24 rays cut it by 49% raw and 47% filtered. Per event, nothing in this family needs a learned correction. That reading was not registered, so the formal outcome stands beside it.

### Other findings

- **Four new rays are not a fix.** They did worse than live in seven of eight motion events. Dropping 24 old rays for four new ones costs more in noise than it gains in freshness.
- **Refresh only what needs it.** Refreshing the wheel and belt every frame raised their error by about 40 to 50%.
- **The floor goes stale too.** Within 1 m of the old spot, live error was 131% in `crate-out` and 289% in `crate-back`, against 31% and 48% for the control. Refreshing the crate alone does nothing for it.
- **The exact room field beat the 24-ray refresh on every crate, the bottle, the can and the disc.** It lost to live on the wheel, belt and switches. It is one ideal, noise-free teacher, not a trained network, and it failed the settled gate over all movers. The registered rules do not reopen it.
- **Little of the light is involved.** Ceiling bounce was 3% to 8% of the diffuse light at the visible vertices, and 18% on the bottle. A 50% error in 4% of the light is about 2% of the total.
- **With practicals on**, from one replicate each: `bottle` 70.2% against 15.7% for its control, `cut-2` 31.5% against 21.9%, `blackout` 24.6% against 16.7%. `crate-out` was better than its control, 29.6% against 52.5%. That single replicate is sampling luck, given the 30–98% range above.

### Follow-up result: one refresh of the crate and the floor

Eight replicates, tag `f1`, scores in [f1-scores.json](results/f1-scores.json). The parity check again found no difference.

| Visible receivers | Live, raw / filtered | Refresh crate only | Refresh crate and floor | Resident control | Cut against live |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crate | 49.8 / 42.7% | 27.3 / 24.9% | 21.6 / 18.7% | 24.8 / 20.4% | 57 / 56% |
| Old spot | 130.6 / 107.1% | 131.3 / 107.7% | 35.0 / 21.6% | 31.2 / 18.2% | 73 / 80% |
| New spot | 61.8 / 56.5% | 61.7 / 56.4% | 44.1 / 31.8% | 27.0 / 27.8% | **29** / 44% |
| Ring, 1–2 m | 29.4 / 19.8% | 29.4 / 19.8% | 29.4 / 19.5% | 28.1 / 18.1% | 0 / 2% |
| Far room | 19.3 / 15.0% | 19.3 / 15.0% | 19.3 / 15.0% | 19.4 / 15.1% | 0 / 0% |

- **It narrowly misses the bar set before the run.** The new spot improved by 29% raw, below one third. The other five cuts pass, and the far room did not move.
- **It is still the best arm tested for this event.** The old spot falls from 131% to near its control.
- **Without it the floor error lasts.** Live error at the old spot was still 127% at frame 60 and 95% at frame 120, and settled near 43% by frame 240.
- **Cost.** It forces 24 crate and 95 static vertices once, or 2,856 bounce rays. An ordinary frame schedules about 20,800 vertices and 41,600 bounce rays, so this adds about 7% to one frame. This is a count, not a timing, and it leaves out shadow rays.

### Limits

- One room, one set of props, scripted motion, and one camera per event. Crate events score only 11 or 12 visible vertices, so their ranges are wide.
- The follow-up tests one event, chosen after seeing its floor error. Its 1 m radius matches the zone where the floor is scored, which favours it.
- A refresh also restarts direct-light averaging at the forced vertices. The scores here cover bounce only, so that cost is not measured.
- Nothing here measures frame time, visible flicker or image quality.

```sh
node aftermath.mjs m2 crate-out
python aftermath_score.py m2
```

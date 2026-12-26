# Can a stored light mixer run a lights-out round?

26 December 2026 · Native WebGPU · [Measurement data](circuit-mixer.json)

**No-go for a fixed table in the playable range.** With the room at rest, a
stored mixer predicts bounced light well as the ceiling circuits fail one by
one. When a crate moves, the bounce around it is wrong by 80% to 160%, and
nothing in a fixed table ever repairs it.

**Worth one more test:** store only the current and next state of the round,
and solve the next state in the background from the room as it is now. A
fresh solve removed most of the crate error. This has not been tried in the
renderer.

These are errors in indirect light on surfaces, measured on the GPU. They are
not screen errors, and nothing here is a frame rate.

## What was tested

- The lighting shader is the current one from `main` at c470b03, with the
  revised ceiling strips. The older bank-study data was not used.
- All twelve overhead circuits start on. One fails per event and stays off
  until reset. Two failure orders were tested: scattered, and front to back.
- States with 2 to 10 failures are held out from the fit, as are their
  complements and every dimmed state.
- Halfway through a second scattered round, a 0.68 × 0.62 × 0.62 m crate
  jumps 2.8 m across the floor. Four events later it disappears.
- The bounce from the practical lamps is the constant term. Direct light and
  its shadow rays stay live and are not part of the table.

| Method | What it stores |
|---|---|
| Addition | The lamps, plus each circuit measured alone |
| Affine fit | A constant and 12 coefficients, fitted to 66 states |
| Round snapshots | The 13 states of one known failure order |
| Live solver | Nothing. This is the game's current sparse solver |

## Room at rest

Mean error over the nine held-out failures, with the worst failure in
brackets. Lower is better.

| Method | Scattered order | Front to back | Props, scattered | Dimmed circuit |
|---|---:|---:|---:|---:|
| Addition | 6.7% (9.1) | 8.8% (10.3) | 6.7% (9.1) | 7.1% (9.1) |
| Affine fit | 6.8% (10.6) | 6.4% (7.3) | 6.9% (7.6) | 7.2% (10.2) |
| Round snapshots | 6.1% (9.1) | 6.1% (6.8) | 4.1% (4.9) | 6.5% (9.0) |
| Live, first frame | 26.0% (38.9) | not run | 17.2% (19.4) | not run |
| Live, 48 frames | 22.1% (36.0) | not run | 11.6% (13.9) | not run |

Snapshots store the exact state being tested, so their 6% is sampling noise
from a 96-visit solve. Addition and the affine fit are close to that floor.
Affine helped in the front-to-back order and not in the scattered one.

Subtracting circuits from the all-on state was worse: 8.3% and 11.9%, with a
worst case of 23.6%.

Dimming covers one circuit at 25%, 50% and 75% power, at three points in the
scattered round. Snapshots simply fade between the two neighbouring states.

With every circuit off, addition and the affine fit both return exactly the
stored lamp field, so no ceiling bounce is left over. After reset, the affine
all-on state is within 5.0% of the reference.

## Moved crate

Error on static surfaces within 1 m of each spot, while the crate is in its
new place. Mean of four failures, with the worst in brackets.

| Method | Where the crate was | Where it is now | Room over 3 m away |
|---|---:|---:|---:|
| Affine table, not updated | 182% (184) | 80% (82) | 6.0% (6.3) |
| Snapshots, not updated | 160% (162) | 80% (82) | 5.4% (5.5) |
| Live, 48 frames | 114% (197) | 41% (68) | 18.9% (19.6) |
| Solved again in the new room | 13% (14) | 6% (6) | 5.4% (5.5) |

- **Stale bounce stays local.** The two spots cover 5.8 m² of a 2,200 m²
  room. The far field is as good as a fresh solve, so a whole-room score hides
  the fault: the static-surface average is only 5.9%.
- **The live solver is slow here too.** The old spot was still 56% wrong four
  events, or 192 frames, after the move.
- **A stored step does not fix live errors.** Adding the stored change to the
  live field just before each failure left 143% at the old spot.
- **Updating from a solved field works.** Starting from a dense solve of the
  previous state in the new room and applying the stored step gave 13% to 25%
  in the events after the move. In the event where the crate moved, it had only
  the old room to start from, and was 71% wrong.

After the crate disappeared, the old table was 138% wrong at its original spot
and matched a fresh solve at the spot it had just left. That second result is
expected: the table was made with that spot empty.

## Memory and time

174,891 vertices. The pass times cover only the mixer's own compute pass, as
the mean of about 1,000 dispatches. The GPU timer ticks in 0.066 ms steps, so
individual readings are coarse.

| Item | Size | Time |
|---|---:|---:|
| 12 circuits plus lamps, half floats | 18.19 MB | 0.050 ms per update |
| 13 snapshots, shared-exponent RGB | 9.09 MB | 0.015 ms per fade |
| Current and next state only | 1.40 MB | not timed separately |
| Solve one state, 96 visits | working buffers not counted | about 0.75 s |
| Rebuild a 13-state table | | 9.5 to 10.0 s |
| Capture the 66 fitting states | | 55 s |

Solve times are wall-clock, include readback, and ran on a shared machine.
Rebuilding a whole table whenever a prop moves is therefore out of the
question. One state per event is the only affordable repair measured here. If
events were 10 s apart, 0.75 s of solving would average roughly 1.3 ms per
frame at 60 frames per second. That is arithmetic, not a measurement.

## Recommendation

1. **Do not** ship the 12-circuit table for a range with movable props.
2. **Try next:** a round with a known failure order that keeps two states and
   fades between them. Solve the next state in the background and restart that
   solve when a prop moves.
3. **Continue only if** screen images beat the live solver on the first frame
   after a switch, the vacated spot recovers before the next event, and complete
   frame times do not get worse.

## Limits

- One room, one camera pose, one crate move. The crate jumped between
  positions, and the destination was not checked for overlap with other props.
- The live solver was scored on its raw bounce, before the filter that smooths
  it for the camera. Its visible error is smaller than these figures suggest. An
  [earlier screen test](range-transfer.md) with the older shader found a much
  smaller gap between the live solver and a table.
- Dimming was not run through the live solver, because the game only switches
  circuits on and off.
- Frame-to-frame flicker, complete frame time and the reset transition were not
  measured.
- Gunfire, the flashlight and shooting out a practical lamp were not exercised.
  They use separate light paths, but a broken lamp would make the constant term
  wrong.
- The reference shares the renderer's lighting model. Two seeds of it differ by
  5.6%. Scores multiply the errors against each seed so that this noise cancels
  on average.

## Reproduction

From `demo/`, with the environment in the
[quality guide](../../demo/tools/quality/README.md). Run one line at a time.
Each takes about a minute or less, except `fit`, which takes about 80 seconds.
Captures stay in the ignored `.research` folder and use about 900 MB.

```sh
git show c470b03:demo/src/range/transport.wgsl > .research/main-transport.wgsl
node tools/quality/mixer-capture.mjs mixer parity .research/main-transport.wgsl
node tools/quality/mixer-capture.mjs mixer live .research/main-transport.wgsl
node tools/quality/mixer-capture.mjs mixer fit .research/main-transport.wgsl
node tools/quality/mixer-capture.mjs mixer refa .research/main-transport.wgsl rest
node tools/quality/mixer-capture.mjs mixer refa .research/main-transport.wgsl blocker
node tools/quality/mixer-capture.mjs mixer refb .research/main-transport.wgsl rest
node tools/quality/mixer-capture.mjs mixer refb .research/main-transport.wgsl blocker
python tools/quality/test_mixer.py
python tools/quality/mixer_score.py mixer
node tools/quality/mixer-bench.mjs mixer
```

`parity` checks that the faster cached reference matches a full evaluation. The
largest difference was 1.2e-7.

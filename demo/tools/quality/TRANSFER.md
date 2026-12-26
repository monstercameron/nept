# Relighting a stationary shoothouse

This is a native experiment for twelve independently switchable ceiling
fixtures. Its only learned parameters are coefficients fit by least squares.
It preserves the shader's live primary and secondary direct-light
estimators. It replaces the indirect solve on static world surfaces.
The viewmodel still uses ray links. Lamps stay on and fixed. A moving
prop, a shot or a change to a lamp violates the assumptions.

## Methods

- **Sparse** runs the existing renderer. It reuses short lists of secondary
  ray hits, refreshes a fraction each frame and invalidates lighting after
  an outage.
- **Single** adds singly lit fixture fields, subtracting repeated
  contributions from the lamps. It is an offline control.
- **Affine** uses a constant and one coefficient per live circuit for each
  color at every vertex.
- **Pairs** adds six coefficients to the affine model. An extra term
  activates when just one of the two strips in a row is on. This gives
  the fit a way to account for the fixture sampling changes observed in
  [the light-bank measurement](../../../research/transport_controls/range-closure.md).

Fit the models on 48 masks, including all-on, all-off, each single light
and its complement. None of the ten test masks or their complements enter
the fit. All states use the same frozen camera and pose. The test is a
generalization check over light configurations within this single room.
It cannot establish generalization to other rooms.

We constrain both models to reproduce the measured all-on and all-off
fields before quantization. For k active strips, subtract the line joining
these fields at k/12. Center each binary feature on that same fraction and
fit the residual by least squares. All six pair features vanish at both
endpoints. The mean linear weight is unidentifiable on centered features.
The minimum-norm solution has zero mean, so we can add the line back to
the constant and the twelve coefficients directly.

Each vertex has 12 existing 16-byte link slots. On a static world vertex
each slot holds two RGB half-float coefficients with two padding halves.
The table fits in the existing buffer. The harness checks agreement
between the packed CPU table and the actual GPU output for every snapshot.
The shader evaluates the model when the light mask changes and copies its
previous indirect result between changes.

## Reproduction

From `demo/` with the [native dependencies](README.md), leave
`RANGE_CLOTH` unset. Use a fresh tag for each dataset. Capture each split
in sequence. All binary fields and tables stay in the ignored
`.research/range-quality` directory.

```sh
node tools/quality/transfer-capture.mjs bank-study fit 96
node tools/quality/transfer-capture.mjs bank-study holdout 192
node tools/quality/transfer-capture.mjs bank-study repeat 192
python tools/quality/transfer_fit.py bank-study
node tools/quality/transfer-bench.mjs bank-study 960 24 2
python tools/quality/transfer_score.py bank-study bench-960-24-2
```

The fit, holdout and repeat splits use different integration seeds.
The two test splits share poses, masks and sample counts. The field
score uses their average as reference. The reported independent score
is the discrepancy between the two individual runs. It measures noise
on a different scale from the error against their average.

The screen target uses the first dense test split with the normal
camera, shadow, reflection, exposure, temporal and display passes.
Screen errors are measured in 8-bit channel levels. Outliers are pixels
where at least one channel misses by more than 12 levels. World and prop
errors use surface area and linear indirect RGB before display mapping.
The screen reference and the candidates share the lighting equation,
camera, geometry and display code. A comparison with an independent
path tracer would answer a different question.

GPU timestamps cover the complete native frame from the first pass
through the last. The surface number sums gather, exchange and estimate.
Readbacks, table fitting, asset loading, browser presentation and physics
are outside those intervals. Each variant first gets a warmup block.
The remaining blocks change the light mask, run sequentially and reverse
the order of the outer variants across cycles. The first, fourth and last
images of each block in the first cycle are saved along with their indirect
fields. The largest 32 × 32 RGB error is located with a sliding square
over each of these images. We also save display frames 2, 3 and the
penultimate frame. The temporal metric measures the RGB RMS change of
signed error between adjacent saved frames within the same lighting
state. A fixed bias cancels. Frames across the switch are never paired.
The reference regenerates the shader's one-frame brightness-change
flags from successive settled fields so display history responds to
the switch. The score includes a
per-mask breakdown, per-block medians and separate switch-frame times.

## Background

The principle of storing the response to lighting basis functions comes
from precomputed radiance transfer. See Sloan, Kautz and Snyder,
[Precomputed Radiance Transfer for Real-Time Rendering in Dynamic,
Low-Frequency Lighting Environments](https://doi.org/10.1145/566570.566612)
(2002). Here the inputs are discrete local circuits. Kristensen, Akenine-Möller and Jensen,
[Precomputed Local Radiance Transfer for Real-Time Lighting Design](https://doi.org/10.1145/1186822.1073334)
(2005), already compressed the indirect component separately for local lights.
They used clustered PCA and unstructured light clouds. Here pair interactions
approximate departures from linearity in the particular light estimators.

## Reference reuse and direct lighting

Use revision `0ee4419` for this historical replay, including its original
renderer and tool versions. Current main already tracks direct samples by
fixture and stratifies fresh samples. Applying the older shader edits a
second time would invalidate the baseline, so the tool rejects that input.

Set `TRANSFER_REUSE=1` for a stationary capture. This caches deterministic
fixture and lamp terms in the observation slope while all six diffuse
directions change on every visit. A mask change restarts the field.
Two groups of eight visits may be in the same ordered GPU queue.
The final readback completes before the next mask. Leave the variable
unset for the ordinary reference. Compare one split with the same seed,
geometry, poses, masks and visit count before substituting references.

```sh
TRANSFER_REUSE=1 node tools/quality/transfer-capture.mjs bank-fast holdout 192
python tools/quality/transfer_compare.py bank-study bank-fast holdout
TRANSFER_DIRECT=1 node tools/quality/transfer-bench.mjs bank-study 1920 24 2
python tools/quality/transfer_score.py bank-study direct-1920-24-2
```

The direct experiment uses live ray links for every variant. It needs
the dense fields and metadata from the first experiment. The fitted
coefficients stay unused. The age variant separates the primary light
sample count from the geometric history. Strata also takes four samples
on a switch and two on ordinary visits. The [results](../../../research/transport_controls/direct-history.json)
include the largest error in mask 2118 at each snapshot in addition to
the overall worst square.

## Testing an edited transport shader

Set `TRANSFER_DIRECT=1` and `TRANSFER_CANDIDATE` to the path of a
replacement transport.wgsl from the demo working directory. For the
recorded test the replacement came from main at 68a6894. Run the
benchmark with `bank-study 1920 24 2` and score `bank-study trial-1920-24-2`.
This performs a paired comparison against the original live shader,
with a SHA-256 of the trial shader in the settings.

For rapid visual checks set `TRANSFER_SCREEN=1` as well. Run with
`bank-study 960 24 1` and score `bank-study screen-960-24-1`.
This renders a fresh reference and a single cycle of the candidate.
It skips all baseline frames and avoids keeping two full renderers
resident. Do not use that run alone to compare speeds.

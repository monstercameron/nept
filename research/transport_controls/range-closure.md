# Can the shoothouse add cached responses when a light switches?

26 December 2026 · Native WebGPU · [Measurement data](range-closure.json)

A simple sum of cached light banks missed the all-on **indirect** field by
3.35% when split left/right and 2.05% when split front/back. Predicting a
partial outage by subtraction was harder. This test uses the interactive
shoothouse geometry, including the wall panels and articulated chains. The
camera and objects stayed still. It measures the incident light on surfaces
before the display pass. It gives no estimate of FPS or visible image error.

## Test

Let B(S) denote the bounced component of irradiance for a set S of live
overheads, with the ordinary lamps left on throughout. For disjoint banks
A and B covering all twelve lights, predict the full field by adding the
two bank fields and subtracting the lamps-only field once. Predict the
first partial field by subtracting the other bank from the full field and
adding the lamps once. These are the same residual with opposite signs.
The reference power for relative error differs between predictions.

Each of four solves used identical ray directions. Six stratified
cosine-weighted rays per active vertex per visit sample the live BVH.
Hit radiance integrates all three barycentric endpoints with the material
sampled at the hit. The first 24 visits initialize the indirect recurrence.
The direct estimate accumulates from the first visit. Each subsequent visit
updates a running average of the indirect field. At 64 steps, the average
covers 240 ray samples per active vertex. They share lighting history.
An increase to 160 steps changes the count to 816 and uses a different
seed. Neither is a converged, independent path-traced ground truth.

Error is 100 times the square root of area-weighted squared RGB residual
divided by area-weighted squared reference RGB. Each triangle assigns a
third of its area to each vertex. The weapon, vertex padding and zero-area
samples are excluded. The included surface area is about 2,202 square
metres. Props comprise only 50 square metres, so the data also reports
them separately. These weights measure the mesh at export scale, including
surfaces hidden from the camera.

## Results

Percent error for reconstructing the full bounced field. Each column
uses a different partition. The final two controls ran on the first seed
only.

| Primary and material model | Seed | Steps | Left/right | Front/back |
|---|---:|---:|---:|---:|
| Live | 572903 | 64 | 3.3521 | 2.0516 |
| Fixed primary | 572903 | 64 | 1.8053 | 0.3196 |
| Fixed primary and material | 572903 | 64 | 1.2248 | 0.00258 |
| Above with clamps removed | 572903 | 64 | 0.0000134 | 0.0000128 |
| Live | 814631 | 160 | 3.3832 | 2.0707 |
| Fixed primary | 814631 | 160 | 1.7774 | 0.3319 |

For the live 160-step run, predicting the partial outage gave 5.04%
left/right and 5.71% front/back. The latter produced at least one negative
channel on 0.33% of the surface area before clamping. Even for the easier
full reconstruction, the front/back **props** error was 6.70%. A whole-room
average hides that problem.

Three mechanisms break additivity in this particular renderer.

1. When the primary fixture loses power, another one changes from the
   secondary light estimator to the primary estimator. Keeping the
   original assignment isolates this change.
2. A switched-off tube can reflect light where a live emitter was excluded
   from the diffuse graph. The next control treats both as non-reflecting.
3. The lighting code caps summed direct irradiance and per-endpoint reflected
   radiance. Removing both caps gives a consistency check on linearity.

The last line of reasoning does not establish physical accuracy. The
controls deliberately change the estimator, reflective materials and
intensity limits. Each row uses its own all-on reference, so the differences
between rows are conditional on the order of the controls. Do not claim
that removing the clamps improves the picture.

## Implication for a fast solver

Keep the live direct visibility test. A precomputed response can initialize
indirect light, but it needs a correction at switching time. Evaluate that
correction against the original model on unseen outage masks, with separate
scores for props and the shell. Compare the first frame after a switch as
well as a stationary view. Moving surfaces invalidate visibility and need
a separate measurement.

## Reproduction

From `demo/`, use the environment in the [quality guide](../../demo/tools/quality/README.md).
The script below reproduces the table one capture at a time. The powers of
two in each mask identify disabled strips. No browser is required.

```powershell
$env:TRANSPORT_SCENE = 'range'
$env:TRANSPORT_FIELD = 'indirect'
foreach ($seed in 572903,814631) {
  $steps = if ($seed -eq 572903) { 64 } else { 160 }
  foreach ($mode in 'live','fixed','fixed-material','linear') {
    if ($steps -eq 160 -and $mode -notin 'live','fixed') { continue }
    $env:TRANSPORT_PRIMARY = $mode
    $tag = "$mode-$seed"
    foreach ($mask in 0,4095,1365,2730,63,4032) {
      $env:TRANSPORT_OFF = "$mask"
      node tools/quality/transport-probe.mjs "$tag-$mask" src/range/renderer.js dense $steps still $seed
      if ($LASTEXITCODE) { throw 'Capture failed' }
    }
    foreach ($a in 1365,63) {
      $b = 4095 - $a
      python tools/quality/transport_closure.py "$tag-0" "$tag-4095" "$tag-$a" "$tag-$b"
      if ($LASTEXITCODE) { throw 'Comparison failed' }
    }
  }
}
Remove-Item Env:TRANSPORT_FIELD, Env:TRANSPORT_PRIMARY, Env:TRANSPORT_SCENE, Env:TRANSPORT_OFF
```

A separate camera-field smoke test integrated the live model for 256 visits
with seed 572903, compared the sparse field at 4, 48 and 128 visits, then
replayed the dense field at 384 × 216 with a 2 × 2 reference grid. The
per-vertex log RMSE of the sparse field fell from 0.04115 to 0.02995 to
0.02399. This score includes the weapon and gives each active vertex equal
weight, so it cannot be compared directly with the table above.

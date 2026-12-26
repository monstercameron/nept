# Predicting indirect light in Range 20

26 December 2026 · [Measurements](range-transfer.json) · [Reproduction](../../demo/tools/quality/TRANSFER.md)

The static table cut the median GPU time of the three surface passes from
0.852 to 0.524 ms at 960 × 540. At 1920 × 1080 those passes fell from
0.852 to 0.590 ms. That saved a smaller share of the entire frame as
resolution increased. Moving objects still require live visibility.
The table stays in this experiment.

## Matched captures

The renderer saw 48 configurations for fitting. Ten unseen configurations
and a second seed for each tested interpolation. The camera, weapon pose
and objects stayed fixed. Both references used 192 visits per mask.
The fit used 96. The two test seeds differed by 5.49% in area-weighted
indirect light on average. Their mean anchors the surface error.
The screen comparison used the first seed with the live display passes.
No neural network was trained for this table.

| Variant | World error | Props error | 540p frame | 1080p frame | 1080p p95 |
|---|---:|---:|---:|---:|---:|
| Sparse at frame 24 | 56.74% | 23.68% | 2.36 ms | 6.75 ms | 18.22 ms |
| Add individual fixtures | 7.47% | 14.63% | — | — | — |
| Affine | 7.42% | 6.73% | 1.97 ms | 6.49 ms | 17.63 ms |
| Pair terms | 6.78% | 6.99% | 1.97 ms | 6.55 ms | 16.65 ms |

Sparse transport updates some world regions only twice in 24 frames.
The field errors above measure indirect light by itself across all world
surfaces. Many are invisible or receive little indirect illumination.
The visible screen includes direct light, materials, the weapon and postprocessing.

| 1080p display metric, in levels out of 255 | Sparse | Affine | Pair terms |
|---|---:|---:|---:|
| RGB RMSE just after switching | 1.572 | 1.311 | 1.316 |
| RGB RMSE after 24 frames | 1.474 | 1.239 | 1.244 |
| Change in error, frames 1 to 2 | 0.286 | 0.203 | 0.202 |
| Change in error, frames 23 to 24 | 0.077 | 0.066 | 0.065 |
| Worst 32 × 32 RGB RMSE | 37.73 | 34.56 | 34.71 |

The largest local error in all three variants was on the face of the
same hanging target at pixel (1252, 362) after switching to mask 2118.
The target was too dark. Its error persisted even with the fitted
indirect component. Check the sampling of its direct light first.

Each 1080p variant rendered 480 measured frames in 20 alternating blocks.
The timing spread is large enough to make the small difference between
the fitted models inconclusive. Their coefficients occupy the original
33,579,072-byte ray-link allocation. All active world vertices matched
the packed CPU evaluation within the parity check. The 48 training states
took 54.8 seconds to render in this run, excluding startup. This setup
expense and the dependency on static geometry matter for an interactive
game. These results alone do not support replacing the live solver.

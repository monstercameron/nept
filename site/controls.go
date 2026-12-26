package main

const rangeControls = `<h2 id="ablation">Switching the networks off</h2>
<p><strong>At the same ray budget the strongest benefit was sharper edges during motion.</strong> Compared with a simple fixed blend, the four networks lowered RGB error by 14.1% and temporal error by 27.5%. Against a more capable hand-written temporal filter, that advantage shrank to 0.6% in RGB and 3.9% at edges. Temporal error was essentially tied. Both non-neural renderers ran slightly faster in the paired tours.</p>
<figure><div class="room-pair">
<div><strong>Fixed blends</strong><img width="384" height="320" src="../site/fixed.png" alt="Blended frames soften target lettering and the outlines of bottles during the walk." loading="lazy"></div>
<div><strong>Hand-written filter</strong><img width="384" height="320" src="../site/analytic.png" alt="Motion-aware filtering restores sharp edges on the moving view." loading="lazy"></div>
<div><strong>All four networks</strong><img width="384" height="320" src="../site/learned.png" alt="The learned filter keeps details visible on target stands and bottles." loading="lazy"></div>
<div><strong>Dense reference</strong><img width="384" height="320" src="../site/reference.png" alt="A denser solve of the same camera pose and materials." loading="lazy"></div>
</div><figcaption>Frame 49 of the walk. Identical 384 &times; 320 crops of 768 &times; 432 images. Compare the rings on the targets and the bottles on the left.</figcaption></figure>
<table>
<caption>Four paths, 25 matched poses each. Mean root mean square error in 8-bit levels. Lower is better. Each single substitution keeps the other three networks active.</caption>
<thead><tr><th scope="col">Control</th><th scope="col">RGB</th><th scope="col">Temporal</th><th scope="col">Edges</th></tr></thead>
<tbody>
<tr><th scope="row">All four networks</th><td>3.567</td><td>2.540</td><td>11.073</td></tr>
<tr><th scope="row">Hold cached light</th><td>3.584</td><td>2.540</td><td>11.076</td></tr>
<tr><th scope="row">Fixed reflection blend</th><td>3.578</td><td>2.549</td><td>11.068</td></tr>
<tr><th scope="row">Hand-written shadow rule</th><td>3.539</td><td>2.533</td><td>11.088</td></tr>
<tr><th scope="row">Fixed display weights</th><td>4.155</td><td>3.504</td><td>15.805</td></tr>
<tr><th scope="row">All fixed rules</th><td>4.155</td><td>3.502</td><td>15.834</td></tr>
<tr><th scope="row">All fixed, plus hand-written temporal filter</th><td>3.587</td><td>2.537</td><td>11.523</td></tr>
</tbody></table>
<p>Replacing the final filter explains most of the loss with fixed rules. Holding the last light measurement increases RGB error by just 0.017 levels. The hand-written shadow rule actually improves aggregate RGB slightly. Its edge score is slightly worse. This test gives little reason to credit the lighting predictor alone for the appearance of the range.</p>
<p>The strong control adds motion-sensitive history rejection, chroma and luminance clipping, sharpening and edge antialiasing. The weak control uses constant display weights. Both keep the same geometric checks and ray pattern. The input clips cover walking, panning, removing a bottle and sliding a bottle. They are development and stress tests in one scene. The separate cloth network was disabled during these image tests.</p>
<p>At each sampled pose the reference recomputes lighting at every vertex for 192 visits, then renders twice the width and height with a 4 &times; 4 ray grid per eligible subpixel. This compares reconstructions of the same approximate lighting model. Temporal error measures changes in the luma residual between saved poses, usually four simulation frames apart. Edge error measures horizontal luma gradients where the reference changes by more than 18 levels. <a href="data/ablation.json">Per-path errors</a>.</p>
<h3>Earlier native timing study</h3>
<p>These historical pairs kept the cloth solver active. The <a href="../thesis/#5-range-20">final paired comparison</a> also removes learned cloth updates and uses the released shadow and traversal changes. It reached 99.64 FPS with inference and 102.20 FPS without it in the fastest pair.</p>
<table>
<caption>Separate paired 1080p runs on an RTX Spark N1X. Compare only within a row. Each pair alternates 60-frame blocks of the same 3,600-frame tour.</caption>
<thead><tr><th scope="col">Paired run</th><th scope="col">NePT</th><th scope="col">Control</th></tr></thead>
<tbody>
<tr><th scope="row"><a href="data/paired-fixed.json">Fixed blends</a></th><td>65.97 FPS</td><td>67.98 FPS</td></tr>
<tr><th scope="row"><a href="data/paired-analytic.json">Hand-written filter</a></th><td>21.98 FPS</td><td>23.35 FPS</td></tr>
</tbody></table>
<p>Both versions include the cloth simulation, weapon flashlight, muzzle flashes and overhead cuts. We discard the first block, wait for submitted GPU work every six frames and divide 3,540 frames by the total timed seconds. Jolt, camera simulation, asset loading, shader compilation, the HUD and browser presentation are outside the timer. These are native rendering rates. The large variation between runs makes a sustained 60 FPS claim unreliable.</p>
<p>In these tests inference costs some time. The open question is whether the learned version reaches a target quality with enough fewer rays to recover that cost. The earlier CUDA results show a speed advantage over a high-sample classic tracer in two rooms. This comparison alone cannot establish that advantage in the shoothouse.</p>
`

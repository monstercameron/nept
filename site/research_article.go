package main

// researchArticle returns the trusted, static body of the research page.
// Figures use currentColor so they follow the surrounding theme.
func researchArticle() string {
	return inferenceGuide + rangeControls + relatedWork + `<h2 id="method">Learning the correction</h2>
<p>NePT began with a narrow question. If a diffuse global illumination solver already knows its transport equation, can a very small network choose better updates than a fixed rule? The scene stays in ordinary arrays of patch radiance. Rays still sample a cosine distribution. The network never stores the scene and never outputs an image.</p>
<p>Later experiments moved the learning to other places: predicting lighting between refreshes, allocating camera samples, and reconstructing sparse reflections and shadows. Those are different models with different training signals. This page keeps them separate, because the evidence for each is different.</p>

<h3>The transport problem</h3>
<p>Give each patch one outgoing RGB radiance. Let <var>F</var> hold the probability that a cosine-weighted ray from patch <var>i</var> first hits patch <var>j</var>, <var>R</var> the diffuse reflectance and <var>E</var> the emission. The solver works on reflected light <var>X</var>, so a bright lamp cannot dominate the error.</p>
<pre><code>L    = E + R F L              discrete diffuse transport
X    = L - E                  reflected radiance only
D    = R F E                  first reflection
r(X) = D + R F X - X          residual, zero at the solution</code></pre>
<p>This is the classical radiosity setting [<a href="#ref-goral">2</a>], a discrete diffuse case of the rendering equation [<a href="#ref-kajiya">1</a>]. In the closed test rooms every row of <var>F</var> sums to one and every albedo is below one, so plain iteration contracts in the maximum norm. That gives a dependable reference. The same guarantee has not been established for the learned update.</p>

<h3>The learned update</h3>
<p>Let <var>s</var> be the previous step and <var>m</var> the mean over patches in one color channel. If every patch saw the same average incoming correction, the remaining bounces would have a closed form, <var>C</var>. The network scales three known directions instead of inventing one:</p>
<pre><code>C     = &rho; m(r) / (1 - m(&rho;))
&Delta;X    = (1 + 0.65a) r  +  0.65b s  +  (0.5 + 0.8c) C
a,b,c = tanh(MLP(albedo and residual statistics))</code></pre>
<p>The MLP is 7 &rarr; 24 &rarr; 24 &rarr; 3 with 867 parameters, shared over rooms and color channels. It returns one triple per channel per step, so it cannot treat two regions of a room differently. Training unrolls six updates and minimizes the log residual. It sees no solved radiance, reference image or teacher trajectory. <var>C</var> is a strong hand-derived prior, which is why the fair baseline is &ldquo;uniform&rdquo;, the update <var>r</var> + <var>C</var> with no network at all.</p>

<h3>Models and training signals</h3>
<table>
<caption>One idea, several models. NeDO is the authors&rsquo; work. The other rows are this project&rsquo;s.</caption>
<thead><tr><th scope="col">Model</th><th scope="col">Shape and parameters</th><th scope="col">Training signal</th><th scope="col">Where it runs</th></tr></thead>
<tbody>
<tr><th scope="row">NeDO</th><td>Graph network, about 110K</td><td>Implicit Euler potential, unsupervised</td><td>Range banners, with the released weights</td></tr>
<tr><th scope="row">NePT update</th><td>7&rarr;24&rarr;24&rarr;3, 867</td><td>Transport residual</td><td>CUDA only</td></tr>
<tr><th scope="row">Motion update</th><td>2&rarr;8&rarr;2, 42</td><td>Converged patch solutions</td><td>CUDA only</td></tr>
<tr><th scope="row">Sample allocation</th><td>4&rarr;12&rarr;6&rarr;1, 145</td><td>Measured camera noise</td><td>CUDA only</td></tr>
<tr><th scope="row">Lighting prediction</th><td>9&rarr;16&rarr;8&rarr;2, 314</td><td>Converged Cornell lighting</td><td>CUDA, browser lab and range</td></tr>
<tr><th scope="row">Reflection blend</th><td>12&rarr;16&rarr;8&rarr;4, 380</td><td>High-sample reflections</td><td>CUDA, lab, and retrained for the range</td></tr>
<tr><th scope="row">Shadow filter</th><td>8&rarr;7&rarr;3&rarr;2, 95 after pruning</td><td>Dense light visibility</td><td>Range only</td></tr>
<tr><th scope="row">Display resolve</th><td>12&rarr;16&rarr;8&rarr;2, 362</td><td>Dense renders</td><td>Range only</td></tr>
</tbody>
</table>
<p>The original NePT solver uses the transport residual as its training loss. The supervised predictors in the browser each target a different part of rendering.</p>

<h2 id="experiments">Experiments in Python and CUDA</h2>
<p>These studies use purpose-built box rooms, analytic spheres and ships, and a fixed camera. All timings come from one NVIDIA RTX Spark N1X. System load was not controlled, so compare rows within a table and not across tables. The full record, including failed variants, is in the <a href="https://github.com/monstercameron/nept/blob/main/research/DEVLOG.md">research log</a>.</p>

<h3>Fewer iterations, but not automatically less time</h3>
<figure>
<svg viewBox="0 0 600 420" role="img" aria-labelledby="convergence-title convergence-desc" fill="none" stroke="currentColor" font-size="15">
<title id="convergence-title">Mean radiance error over eight fixed-transport updates</title>
<desc id="convergence-desc">Logarithmic error scale. After eight updates plain bounce is at 6.81 percent, Anderson(1) 1.38, uniform 0.107 and NePT 0.009. Uniform is lowest at step one. NePT is lowest from step two.</desc>
<g stroke-opacity=".18">
<path d="M64 24.0H428"/>
<path d="M64 100.0H428"/>
<path d="M64 176.0H428"/>
<path d="M64 252.0H428"/>
<path d="M64 328.0H428"/>
</g><g fill="currentColor" stroke="none">
<text x="54" y="29.0" text-anchor="end">100%</text>
<text x="54" y="105.0" text-anchor="end">10%</text>
<text x="54" y="181.0" text-anchor="end">1%</text>
<text x="54" y="257.0" text-anchor="end">0.1%</text>
<text x="54" y="333.0" text-anchor="end">0.01%</text>
<text x="64" y="372" text-anchor="middle">1</text>
<text x="116" y="372" text-anchor="middle">2</text>
<text x="168" y="372" text-anchor="middle">3</text>
<text x="220" y="372" text-anchor="middle">4</text>
<text x="272" y="372" text-anchor="middle">5</text>
<text x="324" y="372" text-anchor="middle">6</text>
<text x="376" y="372" text-anchor="middle">7</text>
<text x="428" y="372" text-anchor="middle">8</text>
<text x="246" y="402" text-anchor="middle">Updates</text></g>
<polyline stroke-width="2" stroke-opacity="0.75" stroke-linejoin="round" stroke-dasharray="2 5" points="64,42.0 116,54.7 168,65.8 220,76.0 272,85.7 324,94.9 376,103.9 428,112.7"/>
<g fill="currentColor" stroke="none">
<circle cx="64" cy="42.0" r="4"><title>Plain bounce, step 1: 58%</title></circle>
<circle cx="116" cy="54.7" r="4"><title>Plain bounce, step 2: 39.4%</title></circle>
<circle cx="168" cy="65.8" r="4"><title>Plain bounce, step 3: 28.2%</title></circle>
<circle cx="220" cy="76.0" r="4"><title>Plain bounce, step 4: 20.7%</title></circle>
<circle cx="272" cy="85.7" r="4"><title>Plain bounce, step 5: 15.4%</title></circle>
<circle cx="324" cy="94.9" r="4"><title>Plain bounce, step 6: 11.7%</title></circle>
<circle cx="376" cy="103.9" r="4"><title>Plain bounce, step 7: 8.88%</title></circle>
<circle cx="428" cy="112.7" r="4"><title>Plain bounce, step 8: 6.81%</title></circle>
<text x="440" y="117.7">Plain bounce 6.81%</text></g>
<polyline stroke-width="2" stroke-opacity="0.75" stroke-linejoin="round" stroke-dasharray="9 5" points="64,42.0 116,55.1 168,72.9 220,102.0 272,128.3 324,142.5 376,152.8 428,165.3"/>
<g fill="currentColor" stroke="none">
<circle cx="64" cy="42.0" r="4"><title>Anderson(1), step 1: 58%</title></circle>
<circle cx="116" cy="55.1" r="4"><title>Anderson(1), step 2: 38.9%</title></circle>
<circle cx="168" cy="72.9" r="4"><title>Anderson(1), step 3: 22.7%</title></circle>
<circle cx="220" cy="102.0" r="4"><title>Anderson(1), step 4: 9.4%</title></circle>
<circle cx="272" cy="128.3" r="4"><title>Anderson(1), step 5: 4.24%</title></circle>
<circle cx="324" cy="142.5" r="4"><title>Anderson(1), step 6: 2.76%</title></circle>
<circle cx="376" cy="152.8" r="4"><title>Anderson(1), step 7: 2.02%</title></circle>
<circle cx="428" cy="165.3" r="4"><title>Anderson(1), step 8: 1.38%</title></circle>
<text x="440" y="170.3">Anderson(1) 1.38%</text></g>
<polyline stroke-width="2" stroke-opacity="0.6" stroke-linejoin="round" points="64,84.5 116,114.4 168,144.0 220,166.8 272,190.1 324,210.6 376,230.9 428,249.7"/>
<g fill="currentColor" stroke="none">
<circle cx="64" cy="84.5" r="4"><title>Uniform, step 1: 16%</title></circle>
<circle cx="116" cy="114.4" r="4"><title>Uniform, step 2: 6.46%</title></circle>
<circle cx="168" cy="144.0" r="4"><title>Uniform, step 3: 2.63%</title></circle>
<circle cx="220" cy="166.8" r="4"><title>Uniform, step 4: 1.32%</title></circle>
<circle cx="272" cy="190.1" r="4"><title>Uniform, step 5: 0.652%</title></circle>
<circle cx="324" cy="210.6" r="4"><title>Uniform, step 6: 0.351%</title></circle>
<circle cx="376" cy="230.9" r="4"><title>Uniform, step 7: 0.19%</title></circle>
<circle cx="428" cy="249.7" r="4"><title>Uniform, step 8: 0.107%</title></circle>
<text x="440" y="254.7">Uniform 0.107%</text></g>
<polyline stroke-width="3.5" stroke-opacity="1" stroke-linejoin="round" points="64,79.9 116,126.3 168,165.5 220,203.1 272,236.8 324,271.3 376,300.8 428,331.5"/>
<g fill="currentColor" stroke="none">
<circle cx="64" cy="79.9" r="4"><title>NePT, step 1: 18.4%</title></circle>
<circle cx="116" cy="126.3" r="4"><title>NePT, step 2: 4.51%</title></circle>
<circle cx="168" cy="165.5" r="4"><title>NePT, step 3: 1.38%</title></circle>
<circle cx="220" cy="203.1" r="4"><title>NePT, step 4: 0.44%</title></circle>
<circle cx="272" cy="236.8" r="4"><title>NePT, step 5: 0.158%</title></circle>
<circle cx="324" cy="271.3" r="4"><title>NePT, step 6: 0.0558%</title></circle>
<circle cx="376" cy="300.8" r="4"><title>NePT, step 7: 0.0228%</title></circle>
<circle cx="428" cy="331.5" r="4"><title>NePT, step 8: 0.009%</title></circle>
<text x="440" y="336.5" font-weight="700">NePT 0.009%</text></g>
</svg>
<figcaption>Mean relative L2 error in patch radiance over 16 held-out rooms, on a logarithmic scale. All methods use the same transport matrix. The error is measured against that matrix&rsquo;s own converged solution. Anderson(1) is a standard acceleration of fixed-point iteration [<a href="#ref-anderson">4</a>].</figcaption>
</figure>
<p>After four updates NePT reached 0.440% error against 1.320% for uniform, and it was better in all 16 rooms. The per-step gain did not pay for itself in this implementation:</p>
<table>
<caption>Solver time for a batch of 16 rooms, excluding transport construction</caption>
<thead><tr><th scope="col">Method</th><th scope="col">Updates</th><th scope="col">Median time</th><th scope="col">Mean error</th></tr></thead>
<tbody>
<tr><th scope="row">Uniform</th><td>4</td><td>0.69 ms</td><td>1.320%</td></tr>
<tr><th scope="row">Uniform</th><td>8</td><td>1.28 ms</td><td>0.107%</td></tr>
<tr><th scope="row">NePT</th><td>4</td><td>6.59 ms</td><td>0.440%</td></tr>
</tbody>
</table>
<p>Eight cheap updates were both faster and more accurate than four learned ones. Random sampling narrowed the case further. With 32 fresh transport samples per patch and 16 steps, a simple damping schedule reached 1.783% error and the noise-trained network 1.877%.</p>

<h3>Ablation: how much is the network?</h3>
<p>The next test replaced only the rule that picks the three coefficients. Transport samples, starting state and step count stayed fixed. The &ldquo;frozen schedule&rdquo; averages the trained network&rsquo;s coefficients over the training rooms, which leaves 12 constants and no inference.</p>
<table>
<caption>Error after four updates. Image columns use 144 &times; 144 patches per wall and an 8,192-path reference.</caption>
<thead><tr><th scope="col">Update rule</th><th scope="col">Patch error, 64 rooms</th><th scope="col">Image error, room 1</th><th scope="col">Image error, room 2</th></tr></thead>
<tbody>
<tr><th scope="row">Plain bounce</th><td>21.220%</td><td>33.650%</td><td>35.309%</td></tr>
<tr><th scope="row">Untrained network</th><td>2.760%</td><td>4.427%</td><td>4.599%</td></tr>
<tr><th scope="row">Uniform</th><td>1.430%</td><td>2.114%</td><td>2.137%</td></tr>
<tr><th scope="row">Three fitted constants</th><td>0.858%</td><td>1.618%</td><td>1.581%</td></tr>
<tr><th scope="row">Frozen schedule</th><td>0.736%</td><td>1.523%</td><td>1.459%</td></tr>
<tr><th scope="row">Adaptive NePT</th><td><strong>0.505%</strong></td><td><strong>1.337%</strong></td><td><strong>1.251%</strong></td></tr>
</tbody>
</table>
<p>Most of the drop from plain bounce comes from the analytic term, which even the untrained network inherits. Live adaptation removes another 31% of patch error relative to the frozen schedule. On screen the two are nearly the same: over 99% of pixels differ by at most one 8-bit level.</p>
<p>Harder light paths make adaptation more useful. With the lamp behind a partition, eight adaptive steps gave 2.174% image error against 4.404% for the frozen schedule. At a 2% target, picked after seeing the curves, the adaptive solver was about 10% faster in that room. With the lamp in front, the timing difference was inconsistent.</p>

<h3>Predicting the lighting you did not refresh</h3>
<p>The larger speedups came from doing less work per frame. Each patch keeps its last ray-traced observation. Between refreshes, the 314-parameter network blends the patch&rsquo;s own rate of change with that of its neighbors, and the result extrapolates the lighting. The network trained on a Cornell room and was tested on an orbital bay it had not seen.</p>
<table>
<caption>Orbital bay at 1920 &times; 1080. Diffuse error is the mean over a separate run of 1,440 frames.</caption>
<thead><tr><th scope="col">Diffuse patches predicted</th><th scope="col">Renderer FPS</th><th scope="col">Image RMSE, 8-bit levels</th><th scope="col">Diffuse error</th></tr></thead>
<tbody>
<tr><th scope="row">75%, learned</th><td>99.75</td><td>2.843</td><td>0.778%</td></tr>
<tr><th scope="row">90%, fixed blend</th><td>108.75</td><td>2.897</td><td>1.563%</td></tr>
<tr><th scope="row">90%, learned</th><td>108.33</td><td>2.883</td><td>1.317%</td></tr>
</tbody>
</table>
<p>The refresh of all patches ran at 73.17 FPS in the same benchmark. The fixed blend is just as fast as the network, so the speed comes from the schedule. The network&rsquo;s contribution is accuracy: 15.7% lower mean diffuse error and 35.0% lower peak error over the long run.</p>

<h3>Sparse reflections, and a transfer failure</h3>
<p>The same pattern held for glossy metal. At half sampling, the network and a fixed filter both ran at about 214 FPS. A model trained on the bay cut RGB error by 4.7% relative to the fixed filter, and by 6.7% at quarter sampling. Its training poses were separate from the evaluation poses but came from the same scene and motion path.</p>
<p>The first version, trained only on the Cornell room, failed on the bay. It blurred mirror pixels that had just been measured, raising mirror RMSE from 4.05 to 22.33. Protecting those pixels fixed that error, and the fix was designed after seeing the test images. A second warning came from removing all the networks in the original bay renderer: image error was essentially unchanged, at 2.795 without them and 2.797 with them.</p>

<h3>What counts as a reference</h3>
<p>No single image here is absolute ground truth. Each reference answers one question and hides others.</p>
<table>
<caption>How the references were built</caption>
<thead><tr><th scope="col">Reference</th><th scope="col">Construction</th><th scope="col">What it cannot show</th></tr></thead>
<tbody>
<tr><th scope="row">Discrete solution</th><td>Plain iteration in float64 until the largest change is below 10<sup>-11</sup></td><td>Error from patches or from the sampled matrix</td></tr>
<tr><th scope="row">Path-traced image</th><td>8,192 paths per pixel, 40 diffuse vertices, sample indices separate from the timed renders</td><td>Light beyond the finite depth. It also contains sampling noise</td></tr>
<tr><th scope="row">Bay image</th><td>Converged lighting on the same patch grid, 256&ndash;2,048 independent camera samples</td><td>Error in the shared patch grid and light links</td></tr>
<tr><th scope="row">Range image</th><td>Dense sampling of NePT&rsquo;s own lighting model in native WebGPU</td><td>Whether that lighting model is physically correct</td></tr>
</tbody>
</table>
<p>The choice matters. When the bay reference was rebuilt with four times as many independent light links, it differed from the first by about 1.76 RMSE. That is a large share of the errors being compared.</p>

<h2 id="webgpu">From CUDA to a WebGPU shoothouse</h2>
<p>The browser work is a separate implementation, and none of the frame rates above describe it. It has two parts. The <a href="../demo/?lab">renderer lab</a> compares sampling modes on triangle scenes, including the Stanford Dragon and Sponza. The <a href="../demo/?range">shoothouse</a> is a playable range with moving targets, breakable props, cloth and changing light. Both need a WebGPU-capable browser.</p>
<p>The 867-parameter solver is not part of either one. In the browser, compute shaders gather light at mesh vertices, and reuse up to 24 diffuse ray hits per vertex. Those links carry current direct light and the previous indirect estimate. Bounces therefore accumulate over frames. The exported lighting predictor fills in between refreshes.</p>

<h3>One frame of the range</h3>
<ol>
<li><strong>Move the scene.</strong> Jolt Physics simulates loose props. Their transforms refit the top level of a two-level ray hierarchy.</li>
<li><strong>Solve the banners.</strong> NeDO deforms the cloth on the GPU and writes the result into both the visible mesh and the ray-tracing triangles.</li>
<li><strong>Gather light.</strong> After four full passes, weapon vertices refresh every four frames, moving targets every three and other surfaces every twelve. A routine refresh replaces two hemisphere samples. A new surface starts with four. The same visibility test applies to every wall, prop and floor.</li>
<li><strong>Predict the rest.</strong> The 314-parameter network extrapolates stale vertices, capped at 15% of the current value.</li>
<li><strong>Rasterize, then trace.</strong> Two fixed subpixel planes record visible surfaces. One pixel in each 2 &times; 2 block is then sampled for floor shadows and glossy reflections.</li>
<li><strong>Reconstruct.</strong> Three networks blend reflections, filter shadows and combine the display history.</li>
</ol>

<h3>Light that changes for a reason</h3>
<p>Twelve overhead strips hang in six rows of two. Each is its own circuit, stored as one bit in a mask that the surface gather, shadow rays, visible tubes, haze and reflected hits all read. During the one-minute tour the circuits fail one at a time in a seeded order until none are left. The rail flashlight switches on after 18.7 seconds.</p>
<ul>
<li><strong>Modeled lamps</strong> cast local light with traced visibility. Shooting out one of the four breakable fixtures removes its light.</li>
<li><strong>Muzzle flashes, fire and sparks</strong> cast shadows using directional depth samples around each emitter. Their reflected light stays separate from the slow lighting history.</li>
<li><strong>The flashlight</strong> follows the animated weapon. A 320 &times; 320 depth map, traced from the lens through the same hierarchy, gives its shadows. It lights visible surfaces and glossy hits. The moving lights also send rays into the room, sample the paint at each hit, and connect those reflections to receivers with a traced visibility check. This adds one diffuse bounce.</li>
</ul>
<figure>
<img src="../media/dark.jpg" width="1920" height="1080" loading="lazy" decoding="async" alt="The shoothouse with every overhead strip dark. Wall lamps, paper lanterns and a lit target frame leave small warm pools of light, with a lantern reflected in the floor.">
<figcaption>With the overhead circuits out, the modeled lamps carry the scene. No ambient fill light is added to the surfaces.</figcaption>
</figure>
<p>Switching light is a hard case for any temporal cache. In an earlier four-lamp test, a combined cache still showed 98.5% of the old-to-new difference on the first frame after a switch. Storing direct lamp energy separately, resetting only affected surfaces and removing a duplicate light contribution reduced that to 18.3%, and to 1.5% after 180 frames.</p>
<p>A test before the flashlight was added freezes the scene at each of the 12 circuit failures. On strongly affected pixels, the first frame after a cut had already covered 96.6% of the change on average, rising to 99.1% by the 64th frame. Shadow error took longer to settle, falling from 0.059 to 0.036 RMSE over the first 16 frames. The image target is the renderer&rsquo;s own settled result, so this measures response and not lighting accuracy. The two tests use different pixels and events and should not be compared directly. The <a href="data/initial-outages.json">full results</a> cover all 12 cuts.</p>
<p>With the gun light active during the later cuts, <a href="data/flashlight-outages.json">another run</a> showed 95.5% response in the first frame and 98.8% by frame 64. Average brightness fell from 20.22 to 17.62 levels per cut across the twelve frozen views. Temporal noise rose from 0.056 to 0.063 levels RMS. Restoring the circuit was a measurement control. During live play the tour leaves each failed strip off until reset.</p>

<h3>NeDO in the same frame</h3>
<figure>
<img src="../media/cloth.jpg" width="1920" height="1080" loading="lazy" decoding="async" alt="A blue fabric banner with white chevrons and a cream target banner hang in the shoothouse near one lit overhead strip.">
<figcaption>The banners use Zhou and colleagues&rsquo; released NeDO weights [<a href="#ref-nedo">3</a>] in WGSL. NePT then lights and ray traces the deformed triangles.</figcaption>
</figure>
<p>Seven banners share 2,688 vertices. Each 1/60-second step applies two NeDO iterations, followed by five red&ndash;black relaxation sweeps added for this scene. Shots arrive as pressure impulses. This is a real-time adaptation and not a reproduction of the paper&rsquo;s results. Convergence, intersections and speed against other cloth solvers have not been measured here.</p>

<h3>What the learned filters changed</h3>
<p>The most controlled range study replayed eight development paths and compared each variant with dense sampling of the same lighting model. Values are averages in 8-bit display levels.</p>
<table>
<caption>Reconstruction ablation on eight development paths. Lower is better.</caption>
<thead><tr><th scope="col">Variant</th><th scope="col">RGB error</th><th scope="col">Temporal error</th><th scope="col">Edge error</th></tr></thead>
<tbody>
<tr><th scope="row">Previous filters</th><td>5.285</td><td>3.486</td><td>16.429</td></tr>
<tr><th scope="row">Retrained reflections only</th><td>5.199</td><td>3.454</td><td>16.414</td></tr>
<tr><th scope="row">Learned display only</th><td>4.952</td><td>3.117</td><td>15.071</td></tr>
<tr><th scope="row">Both</th><td>4.860</td><td>3.094</td><td>15.063</td></tr>
<tr><th scope="row">Both, plus an extra reflection estimate</th><td>4.859</td><td>3.092</td><td>15.064</td></tr>
</tbody>
</table>
<p>The display network accounts for most of the gain. The extra reflection estimate barely moved the final image. For shadows, the deployed filter reduced visibility RMSE by 10.7% against the original hand-written rule on five other camera paths. It did not win everywhere: RGB error rose on one of the five. The projection and history checks around these networks follow familiar temporal reconstruction practice [<a href="#ref-svgf">7</a>, <a href="#ref-taa">8</a>]. No comparison with a published denoiser has been run.</p>

<h3 id="relighting">When a ceiling light switches off</h3>
<p>A hanging target stayed too dark after a switch because the shader gave its new direct-light samples the age of the geometric ray cache. Each surface now tracks the fixture it sampled. Switching to a different fixture triggers four fresh samples. The shader then returns to two per visit.</p>
<p>At 1080p, the average display error after 24 frames fell from 1.47 to 1.13 levels out of 255 over ten light configurations at a fixed pose. Frame-to-frame variation increased slightly. This improvement came from how the shader reuses samples. The neural weights stayed the same.</p>
<p>We also adjusted how the strips distribute light directly beneath them. In four short native runs with a moving camera, the original shader averaged 52.1 FPS and the revised lighting averaged 51.0 FPS. The runs varied too much to claim a speed gain. The <a href="https://github.com/monstercameron/nept/blob/main/research/TRANSPORT.md">light transport report</a> includes matched images, timings, the shadow test and five follow-up studies. Press U in the range to toggle the default 30 Hz cap.</p>

<h3 id="moving-shadows">Where should we sample a moving shadow?</h3>
<p>We gave each method 2,304 light samples per frame on a plane. Sliding a grid toward a predicted shadow edge reduced mean light error from 0.608% to 0.167% across 28 new development scenes. Inserting samples based on the previous frames reached 0.135% in the same single batch. Allowing fresh measurements to guide placement reached 0.117%, but took about ten dependent batches per frame.</p>
<p>We stopped before training a neural solver. Even the 40-step sliding grid lost to the single-batch insertion method in 27 of 28 scenes. The <a href="https://github.com/monstercameron/nept/blob/main/research/SLIDING.md">paired comparison</a> measures reconstruction quality on synthetic shadows. GPU cost in the range remains unknown.</p>

<h3 id="mover-bounce">Can a moving prop pick up bounced light immediately?</h3>
<p>We considered training a small network on ceiling light traced in an empty range. A bottle could then query its new position immediately. But the training data misses the light that a nearby crate blocks or reflects. About one in five rays leaving a prop hit a prop, often the same object.</p>
<p>Across 18,403 rigid prop vertices, the room-only field had 19.4% and 19.3% median error in two settled poses, above our 15% limit. We stopped before training or baking a probe grid. The <a href="https://github.com/monstercameron/nept/blob/main/research/MOVER_BOUNCE.md">moving prop study</a> explains the difference between this check and the first four frames after a move. The playable range still uses the live solver. No speedup was measured.</p>

<p>When a crate moved, refreshing its 24 rays once cut ceiling bounce error on its visible faces from 49.8% to 27.0% over the first four frames. That error was small compared with all the diffuse light on those faces, falling from 1.83% to 0.99%. The surfaces the crate uncovered still carried stale lighting. This first test covers one move and eight independent ray offsets.</p>

<h3 id="ray-traversal">Can the same rays finish sooner?</h3>
<p>We grouped nearby lighting queries by surface orientation and initial ray direction. A ceiling shadow ray can also stop as soon as it hits a blocker. Reflections still need the closest surface. The networks, ray counts and update times stayed the same. All 503 sampled images in a 1080p tour matched the original byte for byte, including all twelve light switches.</p>
<p>We enabled both changes in the range. The final native 1080p replay took 9.97 ms of GPU time per frame on average, down from 10.33 ms. The 95th percentile held at 14.68 ms. Elapsed rendering speed went from 73.9 to 74.9 FPS. Running the original twice produced a 6.9% difference in FPS, so the small change in elapsed speed is inconclusive. The <a href="https://github.com/monstercameron/nept/blob/main/research/TRAVERSAL.md">traversal report</a> includes all three comparisons, the control and reproduction steps.</p>

<h3 id="range-inference">Does inference improve frame rate?</h3>
<p>We replaced all four rendering networks with fixed rules or a hand-written temporal filter. The banners kept five classical cloth sweeps and skipped both learned steps. The fastest matched 1080p replay measured 99.64 FPS with all networks and 102.20 FPS without inference. In reverse order the same two versions reached 86.24 and 87.23 FPS. Both runs used the same ray budget. Across 503 separate image pairs the average absolute RGB difference was 0.59 levels out of 255. Either version can be wrong. The <a href="https://github.com/monstercameron/nept/blob/main/research/RANGE_FPS.md">full comparison</a> includes GPU time, tail latency and the other fixed-rule runs.</p>
<p>We also tried predicting whether a group of screen rays could be skipped. A small network improved on a simple variation rule for 4 &times; 4 pixel tiles at the middle budget. The same rule caught up at 8 &times; 8. Even omitting half the screen samples without paying for classification saved only 0.08 to 0.13 ms of whole-frame GPU time and showed no FPS gain. The <a href="https://github.com/monstercameron/nept/blob/main/research/RAY_CLUSTERS.md">tile study</a> separates offline prediction accuracy from the cost of tracing fewer rays.</p>

<h3 id="shadow-history">Why did the can lose its shadow?</h3>
<p>The worktop stays still when a can slides, so the display filter kept its old color. The renderer now checks the moving object against eight points on the overhead strip in both poses. When the blocked count changes, it retraces that pixel and drops the old color. On the affected wood at 1080p, the can&rsquo;s moving shadow error fell from 31.47 to 2.61 levels. The <a href="https://github.com/monstercameron/nept/blob/main/research/SHADOW_HISTORY.md">comparison images</a> show what changed and how the reference was built.</p>

<h3>Earlier performance measurements</h3>
<p>An early optimization pass cut the range&rsquo;s median GPU span at 1080p from 15.34 to 5.44 ms, mainly through better ray traversal and scheduling. The renderer has since gained a second sample plane, a learned resolve, denser lighting, cloth, the flashlight and individually switched lights. The following measurements predate the current 30 Hz presentation cap, cached diffuse links, moving-light bounce and lens effects.</p>
<table>
<caption>Native WebGPU tour at 1920 &times; 1080, 3,570 frames after warmup</caption>
<thead><tr><th scope="col">GPU work</th><th scope="col">Median</th><th scope="col">Mean</th><th scope="col">95th percentile</th></tr></thead>
<tbody>
<tr><th scope="row">Whole frame span</th><td>43.25 ms</td><td>47.49 ms</td><td>90.18 ms</td></tr>
<tr><th scope="row">Geometry</th><td>7.54 ms</td><td>11.22 ms</td><td>30.54 ms</td></tr>
<tr><th scope="row">Composite</th><td>1.31 ms</td><td>5.16 ms</td><td>23.53 ms</td></tr>
<tr><th scope="row">NeDO cloth</th><td>0.46 ms</td><td>2.58 ms</td><td>17.17 ms</td></tr>
<tr><th scope="row">Light gather</th><td>1.70 ms</td><td>1.71 ms</td><td>2.10 ms</td></tr>
<tr><th scope="row">Screen rays</th><td>1.11 ms</td><td>1.23 ms</td><td>2.03 ms</td></tr>
</tbody>
</table>
<p><strong>90.2% of those frames missed the 16.67 ms budget for 60 FPS.</strong> The mean pass times add up to about 26.7 ms, so a large part of the 47.5 ms span falls between passes. The cause of those gaps has not been isolated. The run excludes the browser&rsquo;s compositor and may include contention from other GPU work. The <a href="data/initial-gpu.json">raw summary</a> is available.</p>

<h2 id="limits">Limits</h2>
<ul>
<li><strong>Speed is mostly scheduling.</strong> Wherever a fixed rule used the same sample budget, it ran about as fast as the network. The measured benefit of learning is lower error.</li>
<li><strong>The lighting predictor transferred only a small benefit.</strong> The range reuses Cornell weights with different proximity and motion inputs. Holding the last measurement was nearly as accurate in these four clips.</li>
<li><strong>The evidence covers few scenes.</strong> Range models were trained and tested in one environment. Several design choices were made after looking at the evaluation cases. Eight paths were reserved for final acceptance, and the log reports no results for them.</li>
<li><strong>The range is not a physical reference.</strong> It clamps bright samples, limits the reach of lights and approximates each floor shadow with one overhead fixture. Its lighting coefficients were fitted to the look of a single image.</li>
<li><strong>Some light paths are missing.</strong> The first-person weapon does not block or appear in secondary rays, and the flashlight adds only a single diffuse bounce.</li>
<li><strong>History can lag.</strong> Reflections of moving objects, newly exposed surfaces and sudden light changes remain the difficult cases.</li>
<li><strong>One machine produced the timings.</strong> There are no controlled results on other GPUs, and no equal-time comparison with hardware ray tracing or established real-time global illumination methods.</li>
</ul>
<p>The next useful experiments follow directly: measure time to a fixed error, run the reserved paths, test an unseen scene, and find the source of the gaps between GPU passes.</p>

<h2 id="reproduce">Reproduce the work</h2>
<p>The local nept checkout contains the code and experiment records. Start with the browser version, which needs a recent Node.js and no Python.</p>
<pre><code>npm ci
npm test
npm run dev

# Open http://localhost:5177/?range or http://localhost:5177/?lab</code></pre>
<p>The Node dependencies include the native WebGPU package for tour profiling. The profiler needs GPU timestamp support, and the script uses Python with Pillow. From the repository root, run these commands in PowerShell.</p>
<pre><code>cd demo
$env:PYTHON = "python"
$env:TOUR_PROFILE = "1"
node tools/quality/tour.mjs my-profile 60 1920
python tools/quality/ablate.py my-quality
node tools/quality/paired.mjs my-fixed 1920 60 fixed
node tools/quality/paired.mjs my-analytic 1920 60 analytic
# Writes .research/range-quality/my-profile/gpu.json</code></pre>
<p>The CUDA studies live in <a href="https://github.com/monstercameron/nept/tree/main/research">research/</a>. They need NumPy, Pillow and a CUDA build of PyTorch. This replays the first experiment with its saved weights, then runs the update-rule ablation. Start at the repository root.</p>
<pre><code>cd research
python -m unittest -v
python experiment.py --load runs/2026-12-25-001/results --out replay
python controls.py
python ablation.py
python paired.py</code></pre>
<p>Expect errors and rankings to be more repeatable than milliseconds. Retraining may not match bit for bit. Close other GPU work, alternate the variants you compare, and report the slow frames along with the median. The <a href="https://github.com/monstercameron/nept/blob/main/demo/DEVLOG.md">WebGPU log</a> and <a href="https://github.com/monstercameron/nept/blob/main/demo/tools/quality/README.md">experiment guide</a> list the remaining commands.</p>` + bibliography()
}

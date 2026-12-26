package main

// inferenceGuide connects the offline solver benchmark to the four independent
// networks in the range. The two pictures are the actual timed CUDA outputs.
const inferenceGuide = `<h2 id="frame-budget">Where do the extra frames come from?</h2>
<p>Look at the green bottle on the workbench. Thousands of neighboring pixels see nearly the same light. A conventional path tracer can estimate that light independently at each pixel, following a new sequence of hits toward the lamps. Each hit can mean another walk through the triangle hierarchy, another material lookup and another shadow test. Taking more paths reduces noise. Halving the standard deviation of independent samples typically takes four times as many paths.</p>
<p><strong>NePT shares the expensive measurements.</strong> It stores incoming light on the mesh, so another pixel looking at the same patch can use the same result. It also keeps that result as the camera moves. Four small networks decide how to use sparse and sometimes stale measurements. A frame always gets fresh geometry and shading. There is no generation of intervening video frames.</p>

<h3>What we timed against a classic path tracer</h3>
<figure>
<div class="room-pair">
<div><strong>Classic &middot; 651.61 ms</strong><img src="../site/classic.png" alt="A diffuse box room rendered with 2,048 paths per pixel." width="384" height="384" loading="lazy"></div>
<div><strong>NePT &middot; 311.05 ms</strong><img src="../site/cached.png" alt="The same camera rendered with 144 by 144 patches per wall and four learned updates." width="384" height="384" loading="lazy"></div>
</div>
<figcaption>Room 1 in CUDA experiment 003. Both are 384 &times; 384 renders. NePT used 48% of the time, including construction of the light links. These timings cover a still image in a simple room. They do not predict the frame rate of the interactive range.</figcaption>
</figure>
<table>
<caption>Median of seven renders on one RTX Spark N1X. Error is relative L2 in linear RGB outside the lamp, measured against a separate 8,192-path render.</caption>
<thead><tr><th scope="col">Room</th><th scope="col">Classic, 2,048 paths/pixel</th><th scope="col">NePT, 144 &times; 144 grid</th><th scope="col">Time ratio</th></tr></thead>
<tbody>
<tr><th scope="row">1</th><td>651.61 ms &middot; 1.490%</td><td>311.05 ms &middot; 1.337%</td><td>2.09&times;</td></tr>
<tr><th scope="row">2</th><td>641.09 ms &middot; 1.446%</td><td>316.36 ms &middot; 1.251%</td><td>2.03&times;</td></tr>
</tbody></table>
<p>The tracer followed 40 diffuse steps per path with explicit lamp sampling. NePT traced 4,096 first hits per patch and reused those links over four updates. Both methods paid for output and transfer. That comparison measures the entire algorithm. At eight paths per pixel the classic tracer took just 1.86 ms in room 1, with 21.636% error. Speed depends on how much noise and bias we accept.</p>

<h3>Inside one 1080p shoothouse frame</h3>
<p>The first four frames populate the cache. On a routine frame the scheduler then selects up to <strong>21,004 of 167,793</strong> eligible mesh vertices for a new measurement. Weapon vertices refresh every fourth frame, moving targets every third and most scenery every twelfth. A stationary vertex refreshes two of its 24 diffuse links per visit and tests light visibility. New or rapidly moving surfaces start with four links. A light switch or newly exposed object can force extra work.</p>
<p>For stationary geometry, two new rays per visit give a nominal 42,008 hemisphere rays instead of 335,586 for a full refresh. Cached links also cost memory and a separate lighting pass. Separately, the shadow and reflection pass visits <strong>518,400 of 2,073,600 pixel locations</strong>. Its sample moves around each 2 &times; 2 block over four frames. It skips rays that a surface does not need. These are different budgets and cannot be multiplied into an FPS claim.</p>
<p>Primary visibility still uses two rasterized samples per pixel. The shader computes the lighting, checks depth and motion, updates cloth, shades materials, adds bloom and maps colors to the screen. All of that work limits the speedup even if ray tracing becomes very cheap.</p>

<h2 id="four-networks">What the 1,151 parameters do</h2>
<p>Each network is a small multi-layer perceptron. During training, a reference tells it which combination of estimates works best. During rendering, WGSL evaluates the saved weights with dot products and two layers of rectified linear units. One set of weights serves every location. The networks produce mixing coefficients. The rays and material data supply the colors.</p>
<h3>1 &middot; Estimate the light between visits</h3>
<p>The lighting network has 9 inputs, hidden layers of 16 and 8, and 2 outputs. Including biases, that is (9 + 1) &times; 16 + (16 + 1) &times; 8 + (8 + 1) &times; 2 = <strong>314 parameters</strong>. It runs separately for red, green and blue on valid vertices awaiting a refresh.</p>
<p>Its inputs describe the last change, the average change at four neighbors, their spread, disagreement with the local change, current light, reflectance, distance to the camera and the age of the measurement. The ninth slot is always zero in this shader. Two sigmoid outputs scale the local and neighboring rates of change independently.</p>
<pre><code>change = age &times; (local weight &times; local rate
              + neighbor weight &times; neighbor rate)
new light = cached light + clamp(change, &minus;15%, +15%)</code></pre>
<p>For example, suppose a point on the table has light level 0.400, rising by 0.006 per frame, while its neighbors rise by 0.003. Change the age below to run the shipped network on those example inputs. The next measurement replaces the prediction.</p>
<figure data-predictor hidden>
<label for="age">Frames since the last measurement</label>
<input id="age" min="0" max="11" step="1" value="5" type="range">
<output for="age" aria-live="polite"></output>
<figcaption>Illustrative values in one linear color channel. Reflectance is 0.65, neighbor spread is 0.001 and the distance feature is 6. The correction is limited to 0.060 in either direction. No WebGPU device is needed.</figcaption>
</figure>
<h3>2 &middot; Reconstruct a reflection</h3>
<p>The 12 &rarr; 16 &rarr; 8 &rarr; 4 reflection network has <strong>380 parameters</strong>. It sees how far the surface moved, whether an old sample is valid, how many local samples agree and how much their brightness varies. Softmax gives four nonnegative weights that sum to one. They blend a fresh estimate, close and wider neighborhoods, and the previous reflection projected into this frame. Surface identity, depth and normal checks reject unrelated samples before blending.</p>
<h3>3 &middot; Keep the contact shadow attached</h3>
<p>The 8 &rarr; 7 &rarr; 3 &rarr; 2 shadow network has <strong>95 parameters</strong>. One output blends a broad shadow estimate with a tighter one. The second controls the contribution of the previous shadow. When the bottle breaks, a geometric test rejects the old shadow where the bottle could have blocked the lamp. That rule also works with the network disabled.</p>
<h3>4 &middot; Stabilize the finished pixel</h3>
<p>The 12 &rarr; 16 &rarr; 8 &rarr; 2 display network has <strong>362 parameters</strong>. It reads disagreement between subpixels, surrounding contrast, motion and the reliability of previous samples. It adjusts spatial smoothing and the amount of history retained during motion. Static pixels use a fixed history limit. Sudden changes and newly visible surfaces can reject history outright.</p>
<p>The tradeoff is measurable. A fixed rule can also skip rays, and it costs less arithmetic. Learning pays off if a cleaner result lets us keep that small ray budget at an acceptable error. The <a href="#ablation">matched shoothouse tests</a> distinguish faster sampling from more accurate reconstruction.</p>
`

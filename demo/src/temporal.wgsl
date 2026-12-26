// Keep the display history separate from the predictor's feedback.
@group(0) @binding(17) var lastDisplay:texture_2d<f32>;
@group(0) @binding(18) var linearClamp:sampler;

@fragment fn temporal(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let q=vec2i(pixel.xy);
  let p=textureLoad(posTex,q,0);
  let normal=textureLoad(normTex,q,0);
  let color=textureLoad(resultTex,q,0).rgb;
  let metal=textureLoad(litTex,q,0).a;
  let glossy=metal>=.05 && normal.w>=.07;
  // A spatial blur widens bright, thin reflections on translating meshes.
  // Use only the temporal resolve there until motion stops.
  let movingMetal=p.w>1024. && metal>.05 && any(f.motion.xyz!=f.prior.xyz);
  let denoise=f.prior.w>1.5 && glossy && !movingMetal;
  let stationary=f.viewport.z>0.;
  let steadyWeight=min(select(.9,.956,f.prior.w>1.5),f.viewport.z/(1.+f.viewport.z));
  if stationary && !denoise {
    return vec4f(mix(color,textureLoad(lastDisplay,q,0).rgb,steadyWeight),1.);
  }
  // Compute velocity from the same world point in two unjittered projections.
  // Half-precision positions otherwise introduce false motion on a still camera.
  let previous=p.xyz+select(vec3f(0),f.prior.xyz-f.motion.xyz,p.w>1024.);
  let velocity=select(vec2f(0),projectPoint(previous,f.lastVP)-projectPoint(p.xyz,f.vp),p.w!=0.);
  let uv=pixel.xy+velocity;
  let speed=length(velocity);
  var lo=color;var hi=color;var total=color*2.;var mass=2.;
  for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
    if x==0 && y==0 {continue;}
    let coord=q+vec2i(x,y);
    if !inside(coord) {continue;}
    let sampleColor=textureLoad(resultTex,coord,0).rgb;
    lo=min(lo,sampleColor);hi=max(hi,sampleColor);
    if denoise {
      let other=textureLoad(posTex,coord,0);
      let n=textureLoad(normTex,coord,0).xyz;
      let plane=abs(dot(other.xyz-p.xyz,normal.xyz));
      if other.w==p.w && dot(n,normal.xyz)>.975 && plane<.012 {
        let difference=dist3(sampleColor,color);
        let w=select(.55,1.,x*y==0)/(1.+3.*difference*difference);
        total+=sampleColor*w;mass+=w;
      }
    }
  }}
  let current=total/mass;
  if stationary {
    // Keep thin highlights even if the current samples miss them.
    return vec4f(mix(current,textureLoad(lastDisplay,q,0).rgb,steadyWeight),1.);
  }
  if f.flags.x==0u || any(uv<vec2f(.5)) || any(uv>f.viewport.xy-.5) || speed>48. {
    return vec4f(current,1.);
  }
  let old=textureLoad(oldPos,vec2i(uv),0);
  let sameSurface=old.w==p.w && distance(previous,old.xyz)<max(.025,.009*distance(p.xyz,f.eye.xyz));
  // A stationary silhouette switches surfaces as the sample moves within a pixel.
  // Only allow that history when neither the camera nor the relevant object moved.
  let stableEdge=f.focus.w==0. && p.w<=1024. && old.w<=1024.;
  if !sameSurface && !stableEdge {return vec4f(current,1.);}
  if p.w==0. && f.focus.w!=0. {return vec4f(current,1.);}
  let historyColor=textureSampleLevel(lastDisplay,linearClamp,uv/f.viewport.xy,0.).rgb;
  let tolerance=select(.012,.055,glossy)+select(.042,.095,denoise)*current;
  let bounded=clamp(historyColor,max(vec3f(0),lo-tolerance),hi+tolerance);
  let change=dist3(current,bounded);
  var weight=select(.9,.94,f.prior.w>1.5 && !movingMetal);
  if speed>.05 || (p.w>1024. && !stableEdge) {
    weight*=mix(.92,.32,smoothstep(0.,16.,speed))*(1.-.8*smoothstep(.06,.52,change));
    // Reflections on moving metal can move independently of the mesh.
    if metal>.05 && p.w>1024. {weight*=1.-.85*smoothstep(.1,1.,speed);}
  }else if !stableEdge {
    weight*=1.-.72*smoothstep(.25,.85,change);
  }else if sameSurface && metal>.05 {
    weight*=1.-.18*smoothstep(.3,.95,change);
  }
  return vec4f(mix(current,bounded,weight),1.);
}

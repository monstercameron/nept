// Presentation only. Never feed the shutter integral back into TAA or the
// lighting estimators. Motion is current-to-previous in full display pixels.

// Meter inverse depth just above the front sight. Ignore the viewmodel even
// during recoil, easing toward a mid-range focus when the sight is obscured.
fn sightSample(pixel:vec2f)->vec2f{
  let p=textureLoad(positionMap,vec2i(pixel),0);
  let depth=dot(p.xyz-f.eye.xyz,f.camera[2].xyz);
  return select(vec2f(0),vec2f(1./max(.5,depth),1.),p.w>1.);
}
fn sightFocus()->vec2f{
  let c=f.size.xy*.5;
  let r=f.size.y*.006;
  let aim=sightSample(c);
  let readings=2.*aim+sightSample(c+vec2f(-r,-.4*r))+
               sightSample(c+vec2f(r,-.4*r))+sightSample(c+vec2f(0.,-1.5*r));
  let mean=(readings.x+.18*max(0.,2.-readings.y))/max(2.,readings.y);
  // Widen the sharp interval to include a thin target even if the other
  // rays land on the back wall. Never widen it to include the pistol.
  let hit=select(mean,aim.x,aim.y>0.);
  return vec2f(min(hit,mean),max(hit,mean));
}

fn apertureRadius(point:vec4f,depth:f32,zoom:f32)->f32{
  // The separately projected pistol has a much shorter depth range. Keep
  // the front post readable and let the nearer grip and hands go softer.
  var radius=1.25+2.05*(1.-smoothstep(.32,.8,depth));
  if point.w!=1.{
    let interval=sightFocus();
    let diopters=1./max(.5,depth);
    let focus=clamp(diopters,interval.x,interval.y);
    let coc=abs(diopters-focus);
    radius=clamp(15.*(coc-.015-.06*focus),0.,3.3);
  }
  return radius*zoom*f.size.y/1080.;
}

// Opposite pairs cover two rings of a disk. Their order keeps the lens
// offsets nearly uncorrelated with shutter time in either pan direction.
const aperturePairs=array<vec2f,4>(
  vec2f(-.29,-.79),vec2f(-.54,-.25),vec2f(.79,-.29),vec2f(-.25,.54));

@fragment fn shutterPresent(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let q=vec2i(pixel.xy);
  let center=textureLoad(stableImage,q,0).rgb;
  let motion=textureLoad(normalMap,q,0).zw*f.controls.w;
  let width=length(motion);
  let moving=width>=.5 && f.gi.y!=0u;
  let zoom=f.controls.z;
  if !moving && zoom<=0. {return vec4f(center,1);}
  let point=textureLoad(positionMap,q,0);
  if point.w==0.{return vec4f(center,1);}
  let depth=dot(point.xyz-f.eye.xyz,f.camera[2].xyz);
  let span=select(0.,min(width,clamp(f.size.x*.018,9.,36.)),moving);
  var radius=0.;
  // In fast turns the shutter dominates. Fade out the disk before the
  // shutter needs more samples than there are aperture pairs.
  if zoom>0. && span<10.{
    radius=apertureRadius(point,depth,zoom)*(1.-smoothstep(5.,10.,span));
  }
  let defocus=radius>.12;
  if !moving && !defocus {return vec4f(center,1);}
  let halfSteps=select(clamp(i32(ceil(span*.38)),1,14),4,defocus);
  let step=motion*(span/(max(width,.5)*f32(2*halfSteps+1)));
  let tolerance=max(.018,.03*depth);
  let separation=select(smoothstep(.12,.8,radius),0.,point.w==1.);
  // Integrate in approximately linear display light, using a symmetric box
  // shutter. Keep a stable sample pattern even in slow pans and ADS.
  var sum=center*center;
  var total=1.;
  for(var i=-halfSteps;i<=halfSteps;i++){
    if i==0{continue;}
    var at=pixel.xy+f32(i)*step;
    if defocus {at+=aperturePairs[abs(i)-1]*(sign(f32(i))*radius);}
    if any(at<vec2f(.5))||any(at>f.size.xy-.5){continue;}
    let neighbor=textureLoad(positionMap,vec2i(at),0);
    if neighbor.w==0. || (neighbor.w==1.)!=(point.w==1.) {continue;}
    let z=dot(neighbor.xyz-point.xyz,f.camera[2].xyz);
    var w=1.;
    if moving {
      let relative=textureLoad(normalMap,vec2i(at),0).zw*f.controls.w-motion;
      let agreement=1.-smoothstep(.65+.08*span,2.+.34*span,length(relative));
      let surface=1.-smoothstep(tolerance,3.*tolerance,abs(z));
      // Surfaces that move together during a pan share the same exposure.
      // Avoid trailing a fast foreground prop across stationary geometry.
      w=max(agreement,surface*select(.0,.7,point.w==neighbor.w));
    }
    // Similar blur at distant depths can mix across silhouettes. Reject
    // layers farther apart in inverse depth even at zero velocity.
    if separation>0. {
      let scale=depth*max(.01,depth+z);
      w*=1.-separation*smoothstep(.025*scale,.09*scale,abs(z));
    }
    let color=sampleImage(at);
    sum+=color*color*w;
    total+=w;
  }
  return vec4f(sqrt(sum/total),1.);
}

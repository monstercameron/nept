// Display history stays independent of the neural transport and reflection caches.
@group(0) @binding(28) var displayNow:texture_2d<f32>;
@group(0) @binding(29) var displayLast:texture_2d<f32>;
@group(0) @binding(30) var stableImage:texture_2d<f32>;

fn screenCell(q:vec2i)->vec2i{return clamp(q,vec2i(0),vec2i(f.size.xy)-1);}
fn toYCoCg(c:vec3f)->vec3f{
  return vec3f(dot(c,vec3f(.25,.5,.25)),.5*(c.x-c.z),.5*c.y-.25*(c.x+c.z));
}
fn fromYCoCg(c:vec3f)->vec3f{return vec3f(c.x+c.y-c.z,c.x+c.z,c.x-c.y-c.z);}

// Five bilinear samples approximate a Catmull-Rom reconstruction. The two
// negative lobes counter the blur from repeated fractional-pixel reprojection.
fn sharpHistory(uv:vec2f)->vec4f{
  let base=floor(uv-.5)+.5;
  let t=uv-base;let u=1.-t;
  let first=-.5*t*u*u;
  let last=-.5*u*t*t;
  let middle=1.-first-last;
  let center=base+t*t*(2.5-1.5*t)/middle;
  let scale=1./f.size.xy;
  let c=textureSampleLevel(displayLast,linear,center*scale,0.);
  let w=textureSampleLevel(displayLast,linear,vec2f(base.x-1.,center.y)*scale,0.);
  let e=textureSampleLevel(displayLast,linear,vec2f(base.x+2.,center.y)*scale,0.);
  let n=textureSampleLevel(displayLast,linear,vec2f(center.x,base.y-1.)*scale,0.);
  let s=textureSampleLevel(displayLast,linear,vec2f(center.x,base.y+2.)*scale,0.);
  let color=c.rgb+(w.rgb-c.rgb)*first.x+(e.rgb-c.rgb)*last.x+
            (n.rgb-c.rgb)*first.y+(s.rgb-c.rgb)*last.y;
  return vec4f(clamp(color,vec3f(0),vec3f(1)),c.a);
}

@fragment fn temporal(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let q=vec2i(pixel.xy);
  let data=textureLoad(displayNow,q,0);
  let now=clamp(data.rgb,vec3f(0),vec3f(1));
  if data.a < -1.5 {return vec4f(now,0.);}
  let fresh=vec4f(now,1.);
  if f.gi.y==0u || !shadowHistoryValid(q){return fresh;}
  let p=textureLoad(positionMap,q,0);
  let velocity=textureLoad(normalMap,q,0).zw;
  let uv=pixel.xy+velocity;
  let speed=length(velocity);
  if p.w==0.||speed>48.||any(uv<vec2f(.5))||any(uv>f.size.xy-.5){return fresh;}
  let cell=vec2i(uv);
  let oldPoint=textureLoad(lastPosition,cell,0);
  if p.w!=oldPoint.w || displayChanged(p.xyz,q) || (f.reactive.y>0. && textureLoad(baseMap,q,0).w<0.){return fresh;}
  // Static surfaces share the hall's ID, so reject disocclusions by position too.
  if p.w==2. && distance(p.xyz,oldPoint.xyz)>max(.028,.008*distance(f.eye.xyz,p.xyz)){
    return fresh;
  }
  let still=speed<.003;
  var previous=textureLoad(displayLast,cell,0);
  if !still {previous=sharpHistory(uv);}
  let current=toYCoCg(now);
  var history=toYCoCg(previous.rgb);
  // Rebuild only pixels affected by a muzzle flash or a light switching.
  let change=abs(current.x-history.x);
  if (f.reactive.x>.002 && (change>.045||p.w==1.)) || (f.reactive.y>0. && change>.22){return fresh;}
  var retention=.978;
  if !still {
    // Clip reprojected history against a local color envelope in motion. Never
    // clamp a steady reflection to a single noisy sample.
    var lo=current;var hi=current;
    var sum=vec3f(0);var squares=vec3f(0);
    for(var j=-1;j<=1;j++){for(var i=-1;i<=1;i++){
      let c=toYCoCg(textureLoad(displayNow,screenCell(q+vec2i(i,j)),0).rgb);
      lo=min(lo,c);hi=max(hi,c);sum+=c;squares+=c*c;
    }}
    let mean=sum/9.;
    let extent=1.35*sqrt(max(vec3f(0),squares/9.-mean*mean))+vec3f(.018,.009,.009);
    history=clamp(history,max(lo-.01,mean-extent),min(hi+.01,mean+extent));
    let reactive=smoothstep(.05,.35,abs(current.x-history.x));
    let detail=smoothstep(.06,.26,hi.x-lo.x);
    retention=mix(.78,.20,smoothstep(.02,5.,speed))*(1.-.8*reactive)*(1.-.66*detail);
  }else{
    // One bright secondary ray should not reset a converged pixel. Check
    // local support before treating a large change as motion in a reflection.
    if change>.2 {
      var support=0.;
      let offsets=array<vec2i,4>(vec2i(-1,0),vec2i(1,0),vec2i(0,-1),vec2i(0,1));
      for(var i=0;i<4;i++){
        let neighbor=toYCoCg(textureLoad(displayNow,screenCell(q+offsets[i]),0).rgb);
        support+=1.-smoothstep(.04,.18,abs(neighbor.x-current.x));
      }
      retention-=.24*smoothstep(.2,.5,change)*smoothstep(1.5,3.5,support);
    }
  }
  let weight=min(retention,previous.a/(previous.a+1.));
  return vec4f(mix(now,fromYCoCg(history),weight),min(48.,previous.a+1.));
}

fn displayAt(q:vec2i)->vec3f{return textureLoad(stableImage,screenCell(q),0).rgb;}
fn sampleImage(pixel:vec2f)->vec3f{return textureSampleLevel(stableImage,linear,pixel/f.size.xy,0.).rgb;}

// Edge-directed subpixel resolve. Work in display space, with a fixed camera
// sample. Thin wires and high-contrast signs should never wobble at rest.
@fragment fn present(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let q=vec2i(pixel.xy);
  let center=displayAt(q);
  let north=displayAt(q+vec2i(0,-1));let south=displayAt(q+vec2i(0,1));
  let east=displayAt(q+vec2i(1,0));let west=displayAt(q+vec2i(-1,0));
  let m=lum(center);let n=lum(north);let s=lum(south);let e=lum(east);let w=lum(west);
  let low=min(m,min(min(n,s),min(e,w)));let high=max(m,max(max(n,s),max(e,w)));
  let contrast=high-low;
  let average=(north+south+east+west)*.25;
  let sharpen=clamp((center-average)*.035,vec3f(-.019),vec3f(.019));
  let threshold=max(.035,.11*high);
  if coverageSamples>1 || contrast<threshold{return vec4f(center+sharpen,1.);}
  let nw=lum(displayAt(q+vec2i(-1,-1)));let ne=lum(displayAt(q+vec2i(1,-1)));
  let sw=lum(displayAt(q+vec2i(-1,1)));let se=lum(displayAt(q+vec2i(1,1)));
  let horizontal=2.*abs(n+s-2.*m)+abs(nw+sw-2.*w)+abs(ne+se-2.*e);
  let vertical=2.*abs(w+e-2.*m)+abs(nw+ne-2.*n)+abs(sw+se-2.*s);
  let alongX=horizontal>=vertical;
  let a=select(w,n,alongX);let b=select(e,s,alongX);
  let negative=abs(a-m)>abs(b-m);
  let neighbor=select(b,a,negative);
  let delta=abs(neighbor-m);
  let normal=select(vec2f(1,0),vec2f(0,1),alongX)*select(1.,-1.,negative);
  let midpoint=pixel.xy+.5*normal;
  let middle=.5*(neighbor+m);
  var distances=vec2f(0);var deviations=vec2f(0);
  for(var side=0;side<2;side++){
    let tangent=abs(normal.yx)*select(1.,-1.,side==0);
    var d=1.;
    for(var k=0;k<5;k++){
      let diff=lum(sampleImage(midpoint+d*tangent))-middle;
      if abs(diff)>=delta*.25 {deviations[side]=diff;break;}
      d+=1.+.5*f32(k);
    }
    distances[side]=d;
  }
  let first=distances.x<distances.y;
  let opposite=select(deviations.y,deviations.x,first)*(m-middle)<0.;
  let edge=select(0.,.5-min(distances.x,distances.y)/(distances.x+distances.y),opposite);
  let subpixel=smoothstep(0.,1.,abs(lum(average)-m)/contrast);
  let offset=max(edge,.33*subpixel*subpixel);
  let aa=sampleImage(pixel.xy+normal*offset);
  return vec4f(mix(center+sharpen,aa,smoothstep(threshold,threshold*1.75,contrast)),1.);
}

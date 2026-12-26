// Signed diagonal differences guide the two missing quadrants. Keep the
// feature order synchronized with resolve.py and the training probe.
@fragment fn learnedTemporal(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let q=vec2i(pixel.xy);
  let data=textureLoad(displayNow,q,0);
  let now=clamp(data.rgb,vec3f(0),vec3f(1));
  let p=textureLoad(positionMap,q,0);
  let normal=textureLoad(normalMap,q,0);
  let velocity=normal.zw;
  let speed=length(velocity);
  let uv=pixel.xy+velocity;
  let cell=screenCell(vec2i(uv));
  let prev=textureLoad(lastPosition,cell,0);
  var valid=f.gi.y!=0u && p.w!=0. && speed<=48.
    && all(uv>=vec2f(.5)) && all(uv<=f.size.xy-.5)
    && p.w==prev.w && !shadowChanged(p.xyz)
    && (p.w!=2. || distance(p.xyz,prev.xyz)<=max(.028,.008*distance(f.eye.xyz,p.xyz)));
  if f.reactive.y>0. && textureLoad(baseMap,q,0).w<0. {valid=false;}
  let impulse=f.reactive.x>.002 || f.reactive.y>0.;
  let moving=speed>=.003;
  var old=vec4f(now,0.);
  if valid {
    if moving {
      if sharpResolve {old=sharpHistory(uv);}
      else {old=textureSampleLevel(displayLast,linear,uv/f.size.xy,0.);}
    }else{old=textureLoad(displayLast,q,0);}
    if impulse && (p.w==1. || abs(lum(old.rgb-now))>.045){valid=false;}
  }
  let w0=textureLoad(displayNow,screenCell(q-vec2i(1,0)),0);
  let w=clamp(w0.rgb,vec3f(0),vec3f(1));
  let e0=textureLoad(displayNow,screenCell(q+vec2i(1,0)),0);
  let e=clamp(e0.rgb,vec3f(0),vec3f(1));
  let n0=textureLoad(displayNow,screenCell(q-vec2i(0,1)),0);
  let n=clamp(n0.rgb,vec3f(0),vec3f(1));
  let s0=textureLoad(displayNow,screenCell(q+vec2i(0,1)),0);
  let s=clamp(s0.rgb,vec3f(0),vec3f(1));
  let avg=(w+e+n+s)*.25;
  let lo=min(now,min(min(w,e),min(n,s)));
  let hi=max(now,max(max(w,e),max(n,s)));
  let limited=clamp(old.rgb,lo-.015,hi+.015);
  let history=select(now,select(old.rgb,limited,moving),valid);
  let count=select(0.,old.a,valid);
  let t=fract(velocity);
  let a0=e+.5*e0.a;let b0=n-.5*n0.a;
  let a1=s+.5*s0.a;let b1=w-.5*w0.a;
  let shift=(e0.a+s0.a-w0.a-n0.a)*.125;
  let diff=lum(now)-lum(avg);
  let c0=abs(lum(a0-b0));let c1=abs(lum(b1-a1));
  let wgt=clamp(1.-4.*vec2f(c0,c1),vec2f(0),vec2f(1));
  let ridge=clamp(((.5*(a0+b0)-now)*wgt.x+(.5*(b1+a1)-now)*wgt.y)*.5,vec3f(-.26),vec3f(.26));
  let coherence=(c0+c1)/(.08+2.*lum(hi-lo));
  let a=vec4f(3.*abs(data.a),5.*abs(diff),2.*lum(hi-lo),lum(now));
  // The signed training tap has a dead zone of half an 8-bit step.
  let side=select(0.,sign(data.a),abs(data.a)>.5/127.);
  let b=vec4f(.2*speed,2.*dot(t,1.-t),.5+6.*sign(diff)*shift,.5+side*lum(w+n-e-s));
  let c=vec4f(4.*abs(lum(history-now)),4.*abs(lum(history-avg)),coherence,.125*count);
  let coeff=resolveNet(min(vec4f(1),a),clamp(b,vec4f(0),vec4f(1)),min(vec4f(1),c));
  let spatial=clamp(now+clamp(avg-now,vec3f(-.26),vec3f(.26))*(coeff.x-.25)+
                    ridge*(coeff.z-.2)+shift*(coeff.w*2.-.6),vec3f(0),vec3f(1));
  let feedback=select(.978,coeff.y*.96,moving);
  let weight=min(feedback,count/(count+1.));
  return vec4f(mix(spatial,history,weight),min(48.,count+1.));
}
@fragment fn learnedPresent(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  return vec4f(textureLoad(stableImage,vec2i(pixel.xy),0).rgb,1.);
}

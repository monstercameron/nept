// Learned spatial and temporal resolve. Keep the
// feature order synchronized with resolve.py and the training probe.
@fragment fn learnedTemporal(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let q=vec2i(pixel.xy);
  let data=textureLoad(displayNow,q,0);
  let now=clamp(data.rgb,vec3f(0),vec3f(1));
  // A zero sample count also rejects this color on the first uncovered frame.
  if data.a < -1.5 {return vec4f(now,0.);}
  let p=textureLoad(positionMap,q,0);
  let normal=textureLoad(normalMap,q,0);
  let velocity=normal.zw;
  let speed=length(velocity);
  let uv=pixel.xy+velocity;
  let cell=screenCell(vec2i(uv));
  let prev=textureLoad(lastPosition,cell,0);
  var valid=f.gi.y!=0u && shadowHistoryValid(q) && p.w!=0. && speed<=48.
    && all(uv>=vec2f(.5)) && all(uv<=f.size.xy-.5)
    && p.w==prev.w && !displayChanged(p.xyz,q)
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
  let w=clamp(textureLoad(displayNow,screenCell(q-vec2i(1,0)),0).rgb,vec3f(0),vec3f(1));
  let e=clamp(textureLoad(displayNow,screenCell(q+vec2i(1,0)),0).rgb,vec3f(0),vec3f(1));
  let n=clamp(textureLoad(displayNow,screenCell(q-vec2i(0,1)),0).rgb,vec3f(0),vec3f(1));
  let s=clamp(textureLoad(displayNow,screenCell(q+vec2i(0,1)),0).rgb,vec3f(0),vec3f(1));
  let avg=(w+e+n+s)*.25;
  let lo=min(now,min(min(w,e),min(n,s)));
  let hi=max(now,max(max(w,e),max(n,s)));
  let limited=clamp(old.rgb,lo-.015,hi+.015);
  let history=select(now,select(old.rgb,limited,moving),valid);
  let count=select(0.,old.a,valid);
  let response=textureLoad(baseMap,q,0).w;
  let gloss=response>0.||response< -1.;
  let receiver=receivesShadow(p,unpackNormal(normal.xy));
  let t=fract(velocity);
  let a=vec4f(3.*data.a,5.*abs(lum(now-avg)),2.*lum(hi-lo),lum(now));
  let b=vec4f(.2*speed,2.*dot(t,1.-t),f32(gloss),f32(receiver));
  let c=vec4f(4.*abs(lum(history-now)),4.*abs(lum(history-avg)),
              5.*abs(lum(history-old.rgb))*f32(valid),.125*count);
  let coeff=resolveNet(min(vec4f(1),a),min(vec4f(1),b),min(vec4f(1),c));
  // Recover texture contrast only where both samples agree and the
  // surrounding range is narrow. Leave silhouettes to the learned filter.
  let detail=.12*(1.-smoothstep(.02,.17,data.a))*(1.-smoothstep(.08,.3,lum(hi-lo)));
  let spatial=clamp(now+clamp(avg-now,vec3f(-.26),vec3f(.26))*(coeff.x-.25-detail),vec3f(0),vec3f(1));
  let feedback=select(.978,coeff.y*.96,moving);
  let weight=min(feedback,count/(count+1.));
  return vec4f(mix(spatial,history,weight),min(48.,count+1.));
}
@fragment fn learnedPresent(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  return vec4f(textureLoad(stableImage,vec2i(pixel.xy),0).rgb,1.);
}

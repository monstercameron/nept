// Instant radiosity for the moving emitters. Sample reflected flux at
// first hits and connect those hits to the receiver through the scene BVH.
// No part of this buffer is fed back into the slow ceiling-light history.
struct ReturnSample {
  location:vec4f, // offset world position and projected disk radius squared
  normal:vec4f,   // normal and squared support
  flux:vec4f,     // reflected RGB scaled by inverse sampling density / pi
}
@group(0) @binding(42) var<storage,read_write> returnsOut:array<ReturnSample>;
@group(0) @binding(43) var<storage,read> returnsIn:array<ReturnSample>;
@group(0) @binding(44) var<storage,read_write> movingOut:array<vec4f>;
@group(0) @binding(45) var<storage,read> movingIn:array<vec4f>;

fn reflectedHit(index:u32,sample:u32)->ReturnSample{
  // Fibonacci sphere for point emitters, radially concentrated disk for
  // the flashlight. Keep the quadrature fixed in the source frame.
  let q=(f32(sample)+.5)/128.;
  let phi=2.39996323*f32(sample);
  let axis=vec2f(cos(phi),sin(phi));
  var origin=f.beamOrigin.xyz;
  var d=vec3f(0);
  var range=21.;
  var omega=4.;
  var tint=vec3f(.93,.97,1.);
  var reach=5.;
  if index==0u{
    let radius=f.beamAxis.w*q;
    let up=cross(f.beamAxis.xyz,f.beamRight.xyz);
    let cosTheta=inverseSqrt(1.+radius*radius);
    d=(f.beamAxis.xyz+radius*(axis.x*f.beamRight.xyz+axis.y*up))*cosTheta;
    // Uniform radius and azimuth on the tangent plane. Convert the
    // differential disk area to solid angle with the projection Jacobian.
    omega=2.*q*f.beamAxis.w*f.beamAxis.w*cosTheta*cosTheta*cosTheta;
    range/=cosTheta;
  }else{
    let e=effects[index-1u];
    origin=e.center.xyz;
    range=e.center.w;
    tint=e.tint.rgb;
    reach=min(range,5.);
    let r=2.*sqrt(q*(1.-q));
    d=vec3f(axis.x*r,1.-2.*q,axis.y*r);
  }
  let hit=rangeHit(origin,d,range,false);
  if hit.ids.x==0u{return ReturnSample();}
  let a=mesh[hit.ids.x];let b=mesh[hit.ids.y];let c=mesh[hit.ids.z];
  let uv=a.uv*hit.bary.x+b.uv*hit.bary.y+c.uv*hit.bary.z;
  let base=paintAt(uv,1.);
  let p=origin+d*hit.t;
  if any(emission(uv,base,p)>vec3f(0)){return ReturnSample();}
  let local=a.n.xyz*hit.bary.x+b.n.xyz*hit.bary.y+c.n.xyz*hit.bary.z;
  if dot(local,local)<.01{return ReturnSample();}
  let n=normalize((objects[u32(a.p.w)].m*vec4f(local,0)).xyz);
  let cosine=-dot(n,d);
  if cosine<=.015{return ReturnSample();}
  let d2=hit.t*hit.t;
  if index==0u{
    tint*=beamPower(q*q,hit.t*dot(d,f.beamAxis.xyz));
  }else{
    tint*=pulseAttenuation(d2,range);
  }
  let rho=mix(vec3f(lum(base)),base,f.transportMode.y);
  // At the source hit, cosine foreshortening cancels the inverse cosine
  // in the area subtended by a given solid angle. Keep a finite footprint
  // to avoid singularities when both ends approach a shared edge.
  let footprint=d2*omega;
  return ReturnSample(vec4f(p+n*.004,clamp(footprint/(128.*cosine),.0025,.40)),
    vec4f(n,reach*reach),vec4f(tint*rho*footprint,0));
}
@compute @workgroup_size(64)
fn seedReturns(@builtin(global_invocation_id) tid:vec3u) {
  let index=tid.y+u32(f.beamOrigin.w==0.);
  returnsOut[index*128u+tid.x]=reflectedHit(index,tid.x);
}

// Resample candidate paths by incident luminance. One exact visibility
// query per nonempty reservoir, including occluders outside the camera.
fn connectReturns(origin:vec3f,n:vec3f,seed:u32)->vec3f{
  var weight=0.;
  var color=vec3f(0);
  var delta=vec3f(0);
  let base=u32(f.beamOrigin.w==0.);
  let last=u32(f.transportMode.z);
  for(var index=base;index<=last;index++){
    let first=index*128u+(seed&7u);
    for(var j=0u;j<16u;j++){
      let s=returnsIn[first+8u*j];
      let d=s.location.xyz-origin;
      let d2=dot(d,d);
      let cosA=dot(n,d);
      let cosB=-dot(s.normal.xyz,d);
      if cosA<=0.||cosB<=0.||d2>=s.normal.w{continue;}
      let fade=1.-smoothstep(.32*s.normal.w,s.normal.w,d2);
      let power=s.flux.rgb*(fade*cosA*cosB/(max(.0001,d2)*(d2+s.location.w)));
      let w=lum(power);
      weight+=w;
      if w>random01(seed+first+j)*weight{
        delta=d;color=power/max(w,.0000001);
      }
    }
  }
  if weight<=.0001{return vec3f(0);}
  let dist=length(delta);
  if dist<=.01{return vec3f(0);}
  let block=rangeHit(origin,delta/dist,dist-.003,true);
  if block.ids.x!=0u{return vec3f(0);}
  return color*(weight/16.);
}

@compute @workgroup_size(64)
fn spreadReturns(@builtin(global_invocation_id) tid:vec3u){
  let i=tid.x;
  if i>=arrayLength(&mesh){return;}
  let v=mesh[i];let id=u32(v.p.w);
  movingOut[i]=vec4f(0);
  if id>=arrayLength(&objects)||objects[id].tint.w<.5{return;}
  var p=(objects[id].m*vec4f(v.p.xyz,1.)).xyz;
  var n=(objects[id].m*vec4f(v.n.xyz,0.)).xyz;
  if id==0u {
    let joints=(vec4u(v.skin.x)>>vec4u(0,8,16,24))&vec4u(255);
    let m=skinMatrix(joints,unpack4x8unorm(v.skin.y));
    let vm=f.camera*f.weapon;
    p=(vm*vec4f(vec4f(v.p.xyz,1)*m,1)).xyz;
    n=(vm*vec4f(vec4f(v.n.xyz,0)*m,0)).xyz;
    if dot(n,f.eye.xyz-p)<0.{n=-n;}
  }
  if dot(n,n)<.0001{return;}
  n=normalize(n);
  let energy=connectReturns(p+n*.005,n,i*104729u);
  movingOut[i]=vec4f(energy,1.);
}

fn movingBounce(i:u32)->vec3f{
  let near=adjacent[i];
  var result=movingIn[i].rgb*2.;
  for(var k=0u;k<4u;k++){result+=movingIn[near[k]].rgb;}
  return result*(2.*diffuseGain/6.);
}

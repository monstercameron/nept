// NePT transport from the pistol rail. Trace a fixed angular lattice from
// the emitter into the same dynamic BVH used by the rest of the solver.
// No camera-space occluder test, mesh redraw or stochastic sample rotation.
@group(0) @binding(34) var beamWrite:texture_storage_2d<r32float,write>;
@group(0) @binding(35) var beamRead:texture_2d<f32>;

@compute @workgroup_size(8,8)
fn beamDepth(@builtin(global_invocation_id) tid:vec3u){
  let size=textureDimensions(beamWrite);
  if any(tid.xy>=size){return;}
  let uv=(vec2f(tid.xy)+.5)/vec2f(size)*2.-1.;
  let up=cross(f.beamAxis.xyz,f.beamRight.xyz);
  let d=f.beamAxis.xyz+(uv.x*f.beamRight.xyz+uv.y*up)*f.beamAxis.w;
  // A non-unit direction gives axial depth, shared by the lookup below.
  var z=0.;
  if dot(uv,uv)<1.04 {
    z=rangeHit(f.beamOrigin.xyz,d,23.,false).t;
  }
  textureStore(beamWrite,vec2i(tid.xy),vec4f(z));
}

fn beamPower(d2:f32,z:f32)->f32{
  let core=exp(-d2*15.);
  let spill=(1.-smoothstep(.24,1.,d2))*(1.-.5*d2);
  let gain=(.8*core+.20*spill)*(1.-smoothstep(14.,21.,z));
  return gain*44./(1.8+z*z*(1.+d2*f.beamAxis.w*f.beamAxis.w));
}

// Estimate short-range diffuse scatter from first hits in the current beam.
// Sample in metres, not screen pixels. A depth discontinuity across a patch
// gives a steep slope and contributes almost no incident power.
fn beamScatter(uv:vec2f,z:f32,size:vec2f,reach:f32)->f32{
  let offsets=array<vec2f,4>(vec2f(.24,.11),vec2f(-.11,.24),vec2f(-.24,-.11),vec2f(.11,-.24));
  var power=0.;
  for(var i=0u;i<4u;i++){
    let st=uv+offsets[i]/(z*f.beamAxis.w);
    let d2=dot(st,st);
    if d2>=1.{continue;}
    let q=min(vec2i((.5*st+.5)*size),vec2i(size)-2);
    let hit=textureLoad(beamRead,q,0).r;
    let dz=abs(hit-z);
    if hit<=0.||dz>=reach{continue;}
    let slope=vec2f(textureLoad(beamRead,q+vec2i(1,0),0).r,
                    textureLoad(beamRead,q+vec2i(0,1),0).r)-hit;
    let step=2.*f.beamAxis.w*hit/size.x;
    let incidence=step*inverseSqrt(step*step+dot(slope,slope));
    power+=beamPower(d2,hit)*incidence*(1.-smoothstep(0.,reach,dz));
  }
  return power*(.018/4.);
}

fn beamEnergy(p:vec3f,n:vec3f)->vec3f{
  if f.beamOrigin.w==0.{return vec3f(0);}
  let r=p-f.beamOrigin.xyz;
  let z=dot(r,f.beamAxis.xyz);
  if z<=.018||z>=21.{return vec3f(0);}
  let right=f.beamRight.xyz;
  let up=cross(f.beamAxis.xyz,right);
  let uv=vec2f(dot(r,right),dot(r,up))/(z*f.beamAxis.w);
  let d2=dot(uv,uv);
  if d2>=1. {return vec3f(0);}
  let facing=max(0.,-dot(r,n)*inverseSqrt(dot(r,r)));
  if facing<=0. {return vec3f(0);}
  let size=vec2f(textureDimensions(beamRead));
  let cell=clamp((.5*uv+.5)*size-.5,vec2f(1.),size-2.001);
  let lo=vec2i(floor(cell));
  let sub=fract(cell);
  // Receiver-slope bias and bilinear comparison keep the beam silhouette
  // continuous as the muzzle moves across sub-texel gaps and thin props.
  let bias=.0025+z*(.0007+.0025*(1.-facing)/max(.12,facing));
  let a=textureLoad(beamRead,lo,0).r;
  let b=textureLoad(beamRead,lo+vec2i(1,0),0).r;
  let c=textureLoad(beamRead,lo+vec2i(0,1),0).r;
  let e=textureLoad(beamRead,lo+vec2i(1,1),0).r;
  let center=vec4f(a,b,c,e);
  let vis=vec4f(center>=vec4f(z-bias));
  // Each bilinear corner shares two neighbours with the original footprint.
  // Project the lens radius through the nearest blocker at that corner, then
  // limit the extra filter to one texel to preserve thin silhouettes.
  let x=vec4f(textureLoad(beamRead,lo+vec2i(-1,0),0).r,textureLoad(beamRead,lo+vec2i(2,0),0).r,
              textureLoad(beamRead,lo+vec2i(-1,1),0).r,textureLoad(beamRead,lo+vec2i(2,1),0).r);
  let y=vec4f(textureLoad(beamRead,lo+vec2i(0,-1),0).r,textureLoad(beamRead,lo+vec2i(1,-1),0).r,
              textureLoad(beamRead,lo+vec2i(0,2),0).r,textureLoad(beamRead,lo+vec2i(1,2),0).r);
  let blocker=min(min(x,y),min(center,min(center.yxwz,center.zwxy)));
  let radius=(.011*size.x/(2.*f.beamAxis.w))*max(vec4f(0),1./max(blocker,vec4f(.02))-1./z);
  let edge=vec4f(z-2.*bias);
  let inner=vec4f(center>=edge);
  let around=.25*(inner.yxwz+inner.zwxy+vec4f(x>=edge)+vec4f(y>=edge));
  let soft=mix(vis,around,.60*smoothstep(vec4f(.05),vec4f(1.),radius));
  let visibility=mix(mix(soft.x,soft.y,sub.x),mix(soft.z,soft.w,sub.x),sub.y);
  var energy=visibility*beamPower(d2,z);
  // Exclude the occluder's own lit face and keep contact shadows grounded.
  let gap=z-min(min(a,b),min(c,e));
  if visibility<.25 && gap>.04{
    let weight=(1.-smoothstep(0.,.25,visibility))*smoothstep(.04,.20,gap);
    energy+=beamScatter(uv,z,size,min(.4,.75*gap))*weight;
  }
  return vec3f(.93,.97,1.)*(energy*facing);
}

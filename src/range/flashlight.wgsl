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
  let cell=(.5*uv+.5)*size-.5;
  let lo=vec2i(floor(cell));
  let sub=fract(cell);
  // Receiver-slope bias and bilinear comparison keep the beam silhouette
  // continuous as the muzzle moves across sub-texel gaps and thin props.
  let bias=.0025+z*(.0007+.0025*(1.-facing)/max(.12,facing));
  let a=textureLoad(beamRead,lo,0).r;
  let b=textureLoad(beamRead,lo+vec2i(1,0),0).r;
  let c=textureLoad(beamRead,lo+vec2i(0,1),0).r;
  let e=textureLoad(beamRead,lo+vec2i(1,1),0).r;
  let vis=vec4f(vec4f(a,b,c,e)>=vec4f(z-bias));
  let visibility=mix(mix(vis.x,vis.y,sub.x),mix(vis.z,vis.w,sub.x),sub.y);
  let core=exp(-d2*15.);
  let spill=(1.-smoothstep(.24,1.,d2))*(1.-.5*d2);
  let gain=(.8*core+.20*spill)*(1.-smoothstep(14.,21.,z));
  return vec3f(.93,.97,1.)*(visibility*gain*facing*44./(1.8+dot(r,r)));
}

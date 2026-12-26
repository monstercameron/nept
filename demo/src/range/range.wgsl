// Two fixed subpixel locations give coverage without changing the camera
// projection from frame to frame. The upper plane also feeds sparse rays.
// Subtract the same offset when measuring motion in display pixels.
fn samplePosition(index:u32)->vec2f {
  return select(vec2f(0),vec2f(select(-.25,.25,index==1u)),coverageSamples==2);
}
struct Frame {
  vp:mat4x4f, camera:mat4x4f, lens:mat4x4f, weapon:mat4x4f,
  eye:vec4f, // w = time
  size:vec4f, // width, height, muzzle, exposure
  anim:vec4f, // base bone, next bone, interpolation, mask of disconnected strips
  controls:vec4f, // weapon light, pressure fronts, ADS, exposure / frame interval
  lamps:vec4f,
  gi:vec4u, // cache frame and history validity
  lastVP:mat4x4f,
  changedLo:vec4f, changedHi:vec4f, // xyz caster bounds, changedLo.w enables rejection
  lastLens:mat4x4f,lastWeapon:mat4x4f,lastAnim:vec4f,reactive:vec4f,
  beamOrigin:vec4f,beamAxis:vec4f,beamRight:vec4f,
  transportMode:vec4f, // indirect enabled, color enabled, pulse count, moving sources active
}
struct ObjectState { m:mat4x4f, tint:vec4f }
struct Bone { a:vec4f,b:vec4f,c:vec4f }
@group(0) @binding(0) var<uniform> f:Frame;
@group(0) @binding(1) var<storage,read> objects:array<ObjectState>;
@group(0) @binding(2) var<storage,read> bones:array<Bone>;
@group(0) @binding(3) var albedo:texture_2d<f32>;
@group(0) @binding(4) var orm:texture_2d<f32>;
@group(0) @binding(5) var bump:texture_2d<f32>;
@group(0) @binding(6) var linear:sampler;
@group(0) @binding(7) var positionMap:texture_2d<f32>;
@group(0) @binding(8) var normalMap:texture_2d<f32>;
@group(0) @binding(9) var baseMap:texture_2d<f32>;
@group(0) @binding(10) var scene:texture_2d<f32>;
@group(0) @binding(11) var glow:texture_2d<f32>;
@group(0) @binding(12) var viewDepth:texture_depth_2d;
@group(0) @binding(21) var irradianceMap:texture_2d<f32>;
@group(0) @binding(22) var rayMap:texture_2d<f32>;
@group(0) @binding(23) var lastReflection:texture_2d<f32>;
@group(0) @binding(24) var lastPosition:texture_2d<f32>;
@group(0) @binding(25) var reflections:texture_2d<f32>;
@group(0) @binding(27) var<storage,read> lastObjects:array<ObjectState>;
// Octahedral normal encoding frees two half-float channels for pixel velocity.
// The four G-buffer attachments still fit the default 32-byte WebGPU limit.
fn foldOct(v:vec2f)->vec2f{
  return (1.-abs(v.yx))*select(vec2f(-1),vec2f(1),v>=vec2f(0));
}
fn packNormal(n:vec3f)->vec2f{
  let xy=n.xy/dot(abs(n),vec3f(1));
  return select(xy,foldOct(xy),n.z<0.);
}
fn unpackNormal(xy:vec2f)->vec3f{
  let z=1.-abs(xy.x)-abs(xy.y);
  return normalize(vec3f(select(xy,foldOct(xy),z<0.),z));
}
struct Vertex {
 @location(0) p:vec4f,@location(1) n:vec4f,@location(2) uv:vec2f,
 @location(3) joints:vec4u,@location(4) weights:vec4f
}
struct Surface {
 @builtin(position) clip:vec4f,@location(0) p:vec3f,@location(1) n:vec3f,@location(2) uv:vec2f,
 @location(3) @interpolate(flat) id:u32,@location(4) irradiance:vec4f,@location(5) previous:vec4f,@location(6) relit:f32
}
fn pose(i:u32,anim:vec4f)->mat3x4f{
  let a=bones[u32(anim.x)+i];let b=bones[u32(anim.y)+i];
  return mat3x4f(mix(a.a,b.a,anim.z),mix(a.b,b.b,anim.z),mix(a.c,b.c,anim.z));
}
fn skinAt(j:vec4u,w:vec4f,anim:vec4f)->mat3x4f{
  return pose(j.x,anim)*w.x+pose(j.y,anim)*w.y+pose(j.z,anim)*w.z+pose(j.w,anim)*w.w;
}
fn skinMatrix(j:vec4u,w:vec4f)->mat3x4f{return skinAt(j,w,f.anim);}
@vertex fn draw(v:Vertex,@builtin(vertex_index) index:u32,@builtin(instance_index) layer:u32)->Surface{
  let id=u32(v.p.w);
  let obj=objects[id];
  var p=(obj.m*vec4f(v.p.xyz,1)).xyz;
  var n=(obj.m*vec4f(v.n.xyz,0)).xyz;
  var clip=f.vp*vec4f(p,1);
  var previous=f.lastVP*(lastObjects[id].m*vec4f(previousPoint(index,v.p.xyz),1));
  if id==0u {
    let m=skinMatrix(v.joints,v.weights);
    let vp=f.weapon*vec4f(vec4f(v.p.xyz,1)*m,1.);
    p=(f.camera*vp).xyz;
    n=(f.camera*f.weapon*vec4f(vec4f(v.n.xyz,0)*m,0)).xyz;
    clip=f.lens*vp;clip.z*=.01;
    let oldSkin=skinAt(v.joints,v.weights,f.lastAnim);
    previous=f.lastLens*(f.lastWeapon*vec4f(vec4f(v.p.xyz,1)*oldSkin,1.));
  }
  clip=vec4f(clip.xy-samplePosition(layer)*vec2f(2.,-2.)/f.size.xy*clip.w,clip.zw);
  if obj.tint.w<.5 {clip=vec4f(2,2,2,1);}
  let light=resolved[index];
  var share=select(light.a,-1.-light.a,light.a<0.);
  var energy=light.rgb;
  if f.transportMode.w>0.{
    energy+=movingBounce(index);
    share*=lum(light.rgb)/max(.000001,lum(energy));
  }
  return Surface(clip,p,n,v.uv,id,vec4f(energy,share),previous,f32(light.a<0.));
}
fn stripShare(code:f32)->f32{return floor(max(0.,code)/64.)/31.;}
fn reflectivity(value:f32)->f32{return select(value,-1.-value,value<0.);}
fn materialRoughness(code:f32)->f32{return f32(u32(max(0.,code))&63u)/63.;}
fn insideTile(t:vec2f,a:vec2f,b:vec2f)->bool{return all(t>=a)&&all(t<b);}
fn emission(uv:vec2f,base:vec3f,p:vec3f)->vec3f{
  let t=uv*2048.;
  if insideTile(t,vec2f(896,1280),vec2f(960,1536)){
    if abs(abs(p.x)-3.1)>.24 || !liveStrip(p) {return vec3f(0);}
    return vec3f(1.72,1.28,.76)*emitterPower;
  }
  if insideTile(t,vec2f(1408,1792),vec2f(1440,1824)){return vec3f(3.42,1.59,.42)*sconcePower;}
  if insideTile(t,vec2f(1280,1664),vec2f(1408,2048)){
    return base*paperPower*vec3f(4.7,2.95,1.06)*smoothstep(.22,.55,base.r);
  }
  return vec3f(0);
}
struct GBuffer{
  @location(0) p:vec4f,@location(1) n:vec4f,@location(2) surface:vec4f,@location(3) irradiance:vec4f
}
@fragment fn geometry(s:Surface)->GBuffer{
  let p=s.p;
  let mat=rangeMaterial(s);
  let base=mat.base;let props=mat.props;let n=mat.normal;let floorSurface=mat.floorSurface;
  let metal=smoothstep(.35,.7,props.b);
  let nx=dpdx(n);let ny=dpdy(n);
  let variance=min(.095,.18*(dot(nx,nx)+dot(ny,ny)));
  let rough=clamp(sqrt(props.g*props.g+variance),.12,.95);
  let ao=.14+.86*props.r;
  let reflection=select(select(0.,.07+.25*metal,metal>.45||rough<.28),concreteGloss,floorSurface);
  let emitted=emission(s.uv,base,p);
  let luminous=any(emitted>vec3f(0));
  let response=select(reflection,0.,luminous);
  let oldPixel=(s.previous.xy/max(.001,s.previous.w)*vec2f(.5,-.5)+.5)*f.size.xy;
  let layer=u32(s.clip.y/f.size.y);
  let center=s.clip.xy-vec2f(0.,f32(layer)*f.size.y);
  let delta=clamp(oldPixel-center-samplePosition(layer),vec2f(-4096.),vec2f(4096.));
  let velocity=select(delta,vec2f(0),abs(delta)<vec2f(.002));
  // Mark changed shading independently of motion so the existing ray and
  // shadow histories still reproject to the same material point.
  let packedResponse=select(response,-1.-response,f.reactive.y>0. && s.relit>.1);
  let roughness=select(rough,.17,floorSurface);
  // All integers through 2047 are exact in a half. Quantize the shadow share
  // independently of roughness without a fifth geometry attachment.
  // The lamp is a separate emitter and must not receive the strip's shadow.
  let beam=select(beamEnergy(p,n),vec3f(0),s.id==0u);
  let indirect=s.irradiance.rgb;
  let power=lum(indirect);
  let share=s.irradiance.w*power/max(1e-6,power+lum(beam));
  let material=round(roughness*63.)+64.*round(31.*clamp(share,0.,1.));
  return GBuffer(vec4f(p,f32(s.id+1u)),vec4f(packNormal(n),velocity),
    vec4f(base*ao*(1.-metalLoss*metal),packedResponse),vec4f(select(indirect+beam,emitted,luminous),select(material,-1.,luminous)));
}
@fragment fn composite(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let q=vec2i(pixel.xy);let point=textureLoad(positionMap,q,0);
  if point.w==0.{return vec4f(0,0,0,1);}
  let p=point.xyz;let eye=f.eye.xyz;let v=normalize(eye-p);
  let id=u32(point.w)-1u;
  let surface=textureLoad(baseMap,q,0);
  let base=vec4f(surface.rgb,reflectivity(surface.w));
  let irradiance=textureLoad(irradianceMap,q,0);
  let n=unpackNormal(textureLoad(normalMap,q,0).xy);
  let facing=pow(clamp(1.-dot(n,v),0.,1.),5.);
  let layerOffset=select(0,i32(f.size.y),q.y>=i32(f.size.y));
  var ao=1.;
  if id==0u{ao=viewmodelContact(q,layerOffset);}else{ao=contact(q);}
  let rays=textureLoad(reflections,q-vec2i(0,layerOffset),0);
  let visibility=1.-nearShadow*shadowValue(rays.a);
  var c=irradiance.rgb*select(base.rgb*ao*visibility,vec3f(1),irradiance.a<0.);
  if irradiance.a>=0.{
    let rough=materialRoughness(irradiance.a);
    let gloss=1.-rough;
    // Approximate the broad part of the specular lobe using NePT's solved
    // illumination. The sharp part still comes from reconstructed BVH rays.
    let fresnel=mix(.035,gloss,facing);
    let diffuseSpec=irradiance.rgb*ao*visibility*fresnel*(.045+.13*gloss);
    c+=diffuseSpec;
    // Reconstruct the narrow directional lobe of the solved patch. Its energy
    // comes from the same cached irradiance and visibility as the diffuse term.
    let dominant=stripCenter(p);
    let toward=normalize(dominant+vec3f(0.,0.,clamp(p.z-dominant.z,-.95,.95))-p);
    let h=v+toward;let halfVector=h*inverseSqrt(max(.000001,dot(h,h)));
    let alignment=max(0.,dot(n,halfVector));
    let alpha=.028+.50*rough*rough;
    let a2=alpha*alpha;
    let shape=a2/max(.0001,1.-alignment*alignment*(1.-a2));
    let intensity=metalLobe*(.019+.070*gloss+1.86*base.w+.23*facing)*(.24+.76*gloss);
    let sheen=f32(f.anim.w<4095.)*tubeFalloff(dominant-p)*shape*shape*max(0.,dot(n,toward))*intensity/(.09+alpha);
    c+=irradiance.rgb*visibility*sheen*mix(vec3f(1.),base.rgb,min(.6,base.w*1.4));
    if id==0u {
      // The broad glancing response is modulated by the solved patch.
      let matte=smoothstep(.55,.60,rough);
      let grain=pow(clamp(1.-dot(n,v),0.,1.),2.);
      let diffuse=base.rgb*matte*(.3+grain*1.8)*fabricSheen;
      let reflected=reflect(-v,n);
      let stripBank=pow(max(0.,reflected.y),4.);
      let glint=(.09+.43*grain+.64*stripBank)*(1.-matte)*steelGlint;
      c+=irradiance.rgb*ao*(diffuse+vec3f(.84,.93,1.)*glint);
    }
    if base.w>0.{
      let reflectance=mix(.32*base.w,.48*gloss,facing);
      c+=rays.rgb*reflectance*mix(vec3f(1),base.rgb,.26);
    }
  }
  let vm=id==0u;
  if !vm {
    // Integrate finite, stretched light volumes along the segment to the
    // surface. The signed closest point works when facing either end of the hall.
    let distanceToEye=distance(p,eye);
    let axis=vec3f(1.27,1.12,.86);
    let ray=-v*axis;
    let inv=1./dot(ray,ray);
    let z=stripRows;
    var density=0.;
    for(var i=0;i<6;i++){
      let left=(vec3f(-3.1,2.43,z[i])-eye)*axis;
      let right=left+vec3f(6.2*axis.x,0.,0.);
      let t=vec2f(dot(left,ray),dot(right,ray))*inv;
      let a=left-t.x*ray;let b=right-t.y*ray;
      let amount=smoothstep(vec2f(-1.),vec2f(.95),t)*smoothstep(vec2f(-1.),vec2f(1.04),distanceToEye-t);
      let live=vec2f((vec2u(u32(f.anim.w))&(vec2u(1u,2u)<<vec2u(u32(i)*2u)))==vec2u(0u));
      density+=dot(amount*live,exp(-shaftWidth*vec2f(dot(a,a),dot(b,b))));
    }
    let mist=vec3f(.036,.113,.16)*density*shaftGain;
    let fog=1.-exp(-.009*haze*max(0.,distanceToEye-4.));
    c=c*(1.-fog)+mist;
  }
  return vec4f(c,1.);
}
@vertex fn screen(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{
  return vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,0.,1.);
}
@fragment fn bloom(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let uv=pixel.xy/ceil(f.size.xy/4.);
  var c=vec3f(0);
  for(var j=-2;j<=2;j++){for(var i=-2;i<=2;i++){
    let o=vec2f(f32(i),f32(j));
    let st=clamp(uv+o*select(4.,1.5,coverageSamples==2)/f.size.xy,.5/f.size.xy,1.-.5/f.size.xy);
    for(var k=0;k<coverageSamples;k++){
      let a=textureSampleLevel(scene,linear,vec2f(st.x,(st.y+f32(k))/f32(coverageSamples)),0.).rgb;
      c+=max(vec3f(0),a-.85)*exp(-.46*dot(o,o))/f32(coverageSamples);
    }
  }}
  return vec4f(c*.148,1.);
}
fn depthAt(q:vec2i,layer:i32)->f32{
  let z=textureLoad(viewDepth,clamp(q,vec2i(0),vec2i(f.size.xy)-1)+vec2i(0,layer),0);
  return .03/(1.-z*.999625);
}
const vmCrease=0.055;
const steelGlint=0.14;
const fabricSheen=0.085;
// Recover camera-space depth for the viewmodel. Its projected depth was
// compressed to one percent to keep the hands clear of level geometry.
fn viewmodelDepth(q:vec2i,layer:i32)->f32{
  let d=textureLoad(viewDepth,clamp(q,vec2i(0),vec2i(f.size.xy)-1)+vec2i(0,layer),0);
  return .03/max(.0001,1.-d*99.9625);
}
fn viewmodelContact(pixel:vec2i,layer:i32)->f32{
  let q=pixel-vec2i(0,layer);
  let center=viewmodelDepth(q,layer);
  let radius=clamp(f.size.x*.009/center,4.,24.);
  var occlusion=0.;
  for(var i=0;i<6;i++){
    let angle=f32(i)*2.39996;
    let offset=vec2i(round(vec2f(cos(angle),sin(angle))*(.16+.15*f32(i))*radius));
    let a=center-viewmodelDepth(q+offset,layer);let b=center-viewmodelDepth(q-offset,layer);
    let high=max(a,b);
    let curvature=high-.94*min(abs(a),abs(b));
    occlusion+=smoothstep(.0007,.0042,curvature)*(1.-smoothstep(.018,.055,high));
  }
  return 1.-occlusion*vmCrease;
}

fn contact(pixel:vec2i)->f32{
  let layer=select(0,i32(f.size.y),pixel.y>=i32(f.size.y));
  let q=pixel-vec2i(0,layer);
  let z=depthAt(q,layer);
  if z<.1{return 1.;}
  let span=clamp(f.size.x*.064/z,3.,28.);
  var occ=0.;
  for(var i=0;i<6;i++){
    let angle=f32(i)*2.39996;
    let offset=vec2i(round(vec2f(cos(angle),sin(angle))*(.16+.15*f32(i))*span));
    let a=z-depthAt(q+offset,layer);let b=z-depthAt(q-offset,layer);
    let slope=min(abs(a),abs(b));
    let h=max(a,b)-slope*.82;
    occ+=smoothstep(.008,.082,h)*(1.-smoothstep(.22,.74,h));
  }
  return 1.-occ*contactWeight;
}
fn displayCurve(input:vec3f)->vec3f{
  // Separate the exposure response from the palette. A gentle cross-channel
  // mix pulls the brightest colored emitters toward white without clipping.
  let rgb=max(input,vec3f(0))*vec3f(whitePoint,1.,2.-whitePoint);
  let peak=max(rgb.r,max(rgb.g,rgb.b));
  let x=mix(rgb,vec3f(lum(rgb)),.065*smoothstep(.18,4.1,peak));
  let display=pow((x*(2.46*x+.037))/(x*(2.49*x+.61)+.14),vec3f(.455));
  let y=lum(display);
  let toe=1.-smoothstep(.07,.45,y);
  let shoulder=smoothstep(.55,.97,y);
  let warmth=smoothstep(.012,.28,display.r-display.b);
  let cyan=smoothstep(.01,.18,display.b-display.r);
  let chroma=display-y;
  let middle=smoothstep(.01,.26,y)*(1.-smoothstep(.56,1.,y));
  let slope=filmContrast+.061;
  let density=(y-.34)*slope+.338;
  let print=mix(.011*smoothstep(0.,.038,y)+.94*y,density,smoothstep(.022,.31,y));
  let curve=mix(print,.982-(1.-y)*.79,shoulder);
  let saturation=chromaGain*(.87+.058*middle-.22*shoulder-.12*toe);
  let tint=vec3f(-.042,.017,.031)*toe*smoothstep(0.,.16,y)+vec3f(.0,.009,.018)*(1.-y)*smoothstep(0.,.039,y);
  let split=mix(vec3f(-.065,.029,.025)*cyan,vec3f(.045,.012,-.027),warmth);
  var color=vec3f(curve)+saturation*chroma+tint+middle*split;
  color+=vec3f(.035,.012,-.029)*smoothstep(.32,.78,y)*(1.-smoothstep(.84,1.,y));
  // Smoothly reduce chroma where the output gamut narrows near black or white.
  let hi=max(color.r,max(color.g,color.b));
  let lo=min(color.r,min(color.g,color.b));
  let gain=min((1.-curve)/max(hi-curve,.0001),curve/max(curve-lo,.0001));
  return mix(vec3f(curve),color,clamp(gain,0.,1.));
}
@fragment fn finish(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let warp=pressureWarp(pixel.xy/f.size.xy);
  let uv=pixel.xy/f.size.xy+warp.xy;
  var halo=vec3f(0);
  for(var j=-2;j<=2;j++){for(var i=-2;i<=2;i++){
    let o=vec2f(f32(i),f32(j));
    halo+=textureSampleLevel(glow,linear,uv+o*select(8.,2.3,coverageSamples==2)/f.size.xy,0.).rgb*exp(-.53*dot(o,o));
  }}
  // Very bright sources produce a horizontal lens bloom. The same HDR
  // buffer drives the narrow core and the low-energy anamorphic wings.
  var wing=vec3f(0);
  for(var i=1;i<=8;i++){
    let t=f32(i);
    let offset=vec2f((.0035+.00088*t)*t,0.);
    let pair=textureSampleLevel(glow,linear,uv-offset,0.).rgb+
             textureSampleLevel(glow,linear,uv+offset,0.).rgb;
    wing+=max(pair-.18,vec3f(0.))*exp(-.34*t);
  }
  halo+=wing*vec3f(.13,.21,.28);
  let r=uv-.5;
  let exposure=f.size.w*exposureBias/(1.+lensFalloff*dot(r,r));
  let q=vec2i(pixel.xy);
  var sum=vec3f(0);
  var disagreement=0.;
  var transmission=1.;
  for(var i=0;i<coverageSamples;i++){
    // Tone-map before averaging so thin emissive edges keep their coverage.
    var layer=textureLoad(scene,q+vec2i(0,i*i32(f.size.y)),0);
    if f.controls.y>0. && any(warp!=vec3f(0)){
      let st=vec2f(uv.x,(uv.y+f32(i))/f32(coverageSamples));
      layer=textureSampleLevel(scene,linear,st,0.);
    }
    transmission=min(transmission,layer.a);
    var hdr=layer.rgb;
    if warp.z>0. {hdr+=warp.z*(hdr+vec3f(.025,.018,.013)*lum(hdr));}
    hdr+=halo*bloomScale;
    let sampleColor=displayCurve(hdr*exposure);
    if i==1 {disagreement=abs(lum(sum-sampleColor));}
    sum+=sampleColor;
  }
  // A particle or pressure front moves independently of the G-buffer.
  // Reserve a value outside the signed range used by the research probes.
  let overlay=transmission<.996 || any(abs(warp.xy)*f.size.xy>vec2f(.25));
  return vec4f(sum/f32(coverageSamples),select(disagreement,-2.,overlay));
}

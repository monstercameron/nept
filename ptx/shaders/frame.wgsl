// The fused frame. Same shading as the captured passes, laid out for memory:
//   surf     depth (25 bits of a float) and object id + 1, 4 B per sample
//   normals  octahedral 14+14 bits, relit and glossy flags
//   motion   two halves, coats   response, roughness and strip share
//   paint    shared-exponent irradiance, 10-bit square-root base color
// Only the lower sample layer is stored. The upper one is shaded, lit and
// blended in registers, then both leave as one packed 8-byte pixel.
@group(9) @binding(30) var<storage,read_write> surfOut:array<u32>;
@group(9) @binding(31) var<storage,read> surf:array<u32>;
@group(9) @binding(32) var<storage,read> surfLast:array<u32>;
@group(9) @binding(33) var<storage,read_write> normalsOut:array<u32>;
@group(9) @binding(34) var<storage,read> normals:array<u32>;
@group(9) @binding(35) var<storage,read_write> motionOut:array<u32>;
@group(9) @binding(36) var<storage,read> motions:array<u32>;
@group(9) @binding(37) var<storage,read_write> coatsOut:array<u32>;
@group(9) @binding(38) var<storage,read> coats:array<u32>;
@group(9) @binding(39) var<storage,read_write> paintOut:array<vec2u>;
@group(9) @binding(40) var<storage,read> paint:array<vec2u>;
@group(9) @binding(41) var<storage,read_write> lightOut:array<vec2u>;
@group(9) @binding(42) var<storage,read> lights:array<vec2u>;
@group(9) @binding(43) var reflectionOut:texture_storage_2d<rgba16float,write>;
@group(9) @binding(44) var haloOut:texture_storage_2d<rgba16float,write>;
@group(9) @binding(45) var haloMap:texture_2d<f32>;
@group(9) @binding(46) var glowOut:texture_storage_2d<rgba16float,write>;
@group(9) @binding(47) var stableOut:texture_storage_2d<rgba16float,write>;
var<workgroup> toned:array<vec4f,1156>;

fn cellIndex(q:vec2i)->i32{return q.y*i32(f.size.x)+q.x;}
fn historyKept(q:vec2i)->bool{return (lights[cellIndex(q)].y&0x40000u)==0u;}
fn sampleRay(at:vec2f,camera:mat4x4f,lens:mat4x4f)->vec3f{
  let plane=(at/f.size.xy-.5)*vec2f(2.,-2.)/vec2f(lens[0].x,lens[1].y);
  return camera[2].xyz+plane.x*camera[0].xyz+plane.y*camera[1].xyz;
}
fn wordDepth(w:u32)->f32{return bitcast<f32>(w&0xffffff80u);}
fn pointFrom(w:u32,q:vec2i)->vec4f{
  let high=q.y>=i32(f.size.y);
  let at=vec2f(q)+vec2f(.5)+samplePosition(select(0u,1u,high))-vec2f(0.,select(0.,f.size.y,high));
  let p=f.eye.xyz+wordDepth(w)*sampleRay(at,f.camera,f.lens);
  return select(vec4f(p,f32(w&127u)),vec4f(0),w==0u);
}
fn loadPoint(q:vec2i,mip:i32)->vec4f{return pointFrom(surf[cellIndex(q)],q);}
fn loadLastPoint(q:vec2i,mip:i32)->vec4f{
  let w=surfLast[cellIndex(q)];
  return vec4f(0.,0.,0.,f32(w&127u));
}
// How far a point sits from the surface stored in last frame's cell.
fn lastGap(q:vec2i,p:vec3f)->f32{
  let depth=wordDepth(surfLast[cellIndex(q)]);
  let clip=f.lastVP*vec4f(p,1.);
  let at=((vec2f(q)+vec2f(.5)+samplePosition(0u))/f.size.xy-.5)*vec2f(2.,-2.);
  return length(vec3f((clip.xy-at*depth)/vec2f(f.lens[0].x,f.lens[1].y),clip.w-depth));
}
fn depthAt(q:vec2i,layer:i32)->f32{
  let w=surf[cellIndex(clamp(q,vec2i(0),vec2i(f.size.xy)-1)+vec2i(0,layer))];
  // The viewmodel was drawn into the first percent of the depth range.
  return select(select(wordDepth(w),.0303,(w&127u)==1u),80.,w==0u);
}
fn viewmodelDepth(q:vec2i,layer:i32)->f32{
  let w=surf[cellIndex(clamp(q,vec2i(0),vec2i(f.size.xy)-1)+vec2i(0,layer))];
  return select(300.,wordDepth(w),(w&127u)==1u);
}
fn loadNormal(q:vec2i,mip:i32)->vec4f{
  let i=cellIndex(q);
  let w=normals[i];
  return vec4f(vec2f(f32(w&16383u),f32((w>>14u)&16383u))*(2./16383.)-1.,unpack2x16float(motions[i]));
}
fn coatResponse(w:u32)->f32{
  let r=f32(w&4095u)*(.5/4095.);
  return select(r,-1.-r,(w&0x800000u)!=0u);
}
fn coatMaterial(w:u32)->f32{return select(f32((w>>12u)&2047u),-1.,(w&0x1000000u)!=0u);}
// Only the class of the response: glossy and relit flags beside the normal.
fn loadGloss(q:vec2i,mip:i32)->f32{
  let w=normals[cellIndex(q)];
  let r=select(0.,.25,(w&0x10000000u)!=0u);
  return select(r,-1.-r,(w&0x20000000u)!=0u);
}
fn receiverAt(q:vec2i)->bool{return (normals[cellIndex(q)]&0x40000000u)!=0u;}
fn loadSurface(q:vec2i)->vec2f{
  let w=surf[cellIndex(q)];
  return vec2f(wordDepth(w),f32(w&127u));
}
fn loadBase(q:vec2i,mip:i32)->vec4f{
  let i=cellIndex(q);
  let c=paint[i].y;
  let r=vec3f(f32(c&1023u),f32((c>>10u)&1023u),f32(c>>20u&1023u))*(1.3/1023.);
  return vec4f(r*r,coatResponse(coats[i]));
}
fn loadIrradiance(q:vec2i,mip:i32)->vec4f{
  let i=cellIndex(q);
  return vec4f(unpackShared(paint[i].x),coatMaterial(coats[i]));
}
// RGB9E5
fn packShared(c:vec3f)->u32{
  let x=clamp(c,vec3f(0),vec3f(65000.));
  let peak=max(max(x.r,x.g),max(x.b,1.6e-5));
  let e=(bitcast<u32>(peak*1.001)>>23u)-111u; // rounding cannot overflow the mantissa
  let scale=bitcast<f32>((151u-e)<<23u);
  let m=vec3u(x*scale+.5);
  return m.r|(m.g<<9u)|(m.b<<18u)|(e<<27u);
}
fn unpackShared(w:u32)->vec3f{
  let scale=bitcast<f32>(((w>>27u)+103u)<<23u);
  return vec3f(f32(w&511u),f32((w>>9u)&511u),f32((w>>18u)&511u))*scale;
}
// The lowest bit of blue carries one flag per sample. First: a particle covers
// the pixel. Second: a shadow edge crossed it, so its history restarts.
fn packLight(c:vec3f,flag:bool)->u32{
  let w=packShared(c);
  return select(w&~0x40000u,w|0x40000u,flag);
}
fn unpackLight(w:u32)->vec3f{return unpackShared(w&~0x40000u);}

struct Texel{point:vec4f,normal:vec4f,surface:vec4f,irradiance:vec4f}

// Primary visibility in two launches. The first traces one sample per 2x2
// pixels. Where four of them around a cell meet the same triangle, the seven
// other samples of the cell lie inside it, because a triangle is convex, and
// the inverse of its depth is linear across the screen. Only a surface
// smaller than the cell could hide between the four. Other cells trace.
fn sightAt(p:vec2u,layer:u32){
  let index=(p.y+layer*u32(f.size.y))*u32(f.size.x)+p.x;
  let plane=((vec2f(p)+.5+samplePosition(layer))/f.size.xy-.5)*vec2f(2.,-2.)/vec2f(f.lens[0].x,f.lens[1].y);
  let hit=allSight(f.camera[2].xyz+plane.x*f.camera[0].xyz+plane.y*f.camera[1].xyz,.0003,200.);
  visOut[index]=hit.x;
  let depth=bitcast<f32>(hit.y)*select(1.,1./weaponScale,hit.z==1u);
  surfOut[index]=select((bitcast<u32>(depth)&0xffffff80u)|hit.z,0u,hit.x==0xffffffffu);
}
@compute @workgroup_size(1) fn sightCoarse(@builtin(global_invocation_id) tid:vec3u){sightAt(tid.xy*2u,0u);}
@compute @workgroup_size(1) fn sightFine(@builtin(global_invocation_id) tid:vec3u){
  let q=tid.xy*2u;let wide=u32(f.size.x);let high=u32(f.size.y);let i=q.y*wide+q.x;
  var k=1u;
  if q.x+2u<wide&&q.y+2u<high{
    let v=vis[i];
    if v==vis[i+2u]&&v==vis[i+2u*wide]&&v==vis[i+2u*wide+2u]&&v!=0xffffffffu{
      let a=surf[i];
      let z=1./wordDepth(a);
      let dx=(1./wordDepth(surf[i+2u])-z)*.5;let dy=(1./wordDepth(surf[i+2u*wide])-z)*.5;
      while k<8u{
        let x=k&1u;let y=(k>>1u)&1u;let l=k>>2u;let half=.5*f32(l);
        let o=i+x+(y+l*high)*wide;
        visOut[o]=v;
        surfOut[o]=(bitcast<u32>(1./(z+dx*(f32(x)+half)+dy*(f32(y)+half)))&0xffffff80u)|(a&127u);
        k++;
      }
      return;
    }
  }
  while k<8u{sightAt(q+vec2u(k&1u,(k>>1u)&1u),k>>2u);k++;}
}
// Triangle, distance bits and object id + 1. Bodies come from the ray target.
fn allSight(d:vec3f,near:f32,far:f32)->vec3u{return vec3u(0xffffffffu,0u,0u);}

// One shading per sample. Position and texture gradients are analytic. The
// small terms that need a neighbor (relief shift, relief slope, normal
// variance) come from the 2x2 quad and drop out across triangle borders.
fn shadeQuad(q:vec2u,layer:u32)->Texel{
  let cell=vec2u(q.x,q.y+layer*u32(f.size.y));
  let own=vis[cell.y*u32(f.size.x)+q.x];
  let hit=own!=0xffffffffu;
  let lane=(q.x&1u)|((q.y&1u)<<1u);
  let beside=quadRead(own,lane^1u);let above=quadRead(own,lane^2u);let across=quadRead(own,lane^3u);
  if !hit&&beside==own&&above==own&&across==own {return Texel(vec4f(0),vec4f(0),vec4f(0),vec4f(0));}
  let ndc=((vec2f(q)+.5+samplePosition(layer))/f.size.xy-.5)*vec2f(2.,-2.);
  let s=shadeTriangle(select(0u,own,hit),true,cell,ndc,vec2u(select(0u,1u,beside==own),select(0u,1u,above==own)));
  if !hit {return Texel(vec4f(0),vec4f(0),vec4f(0),vec4f(0));}
  return Texel(s.g.p,s.g.n,s.g.surface,s.g.irradiance);
}
fn packTexel(i:u32,t:Texel){
  let oct=vec2u(clamp(t.normal.xy*.5+.5,vec2f(0),vec2f(1))*16383.+.5);
  let r=t.surface.w;
  let relit=r<0.;
  let response=select(r,-1.-r,relit);
  normalsOut[i]=oct.x|(oct.y<<14u)|select(0u,0x40000000u,receivesShadow(t.point,unpackNormal(t.normal.xy)))|select(0u,0x10000000u,response>0.)|select(0u,0x20000000u,relit);
  motionOut[i]=pack2x16float(t.normal.zw);
  let luminous=t.irradiance.a<0.;
  coatsOut[i]=u32(clamp(response,0.,.5)*(4095./.5)+.5)|(u32(max(0.,t.irradiance.a))<<12u)|
    select(0u,0x800000u,relit)|select(0u,0x1000000u,luminous);
  let c=vec3u(min(sqrt(max(t.surface.rgb,vec3f(0)))*(1./1.3),vec3f(1.))*1023.+.5);
  paintOut[i]=vec2u(packShared(t.irradiance.rgb),c.r|(c.g<<10u)|(c.b<<20u));
}
// Bounds of the screen motion in every quarter of a 16x8 block, one warp of
// the surface pass, for the shutter. The
// viewmodel is moved out of range of everything else and an empty pixel opens
// the bounds, so close bounds also mean one kind of surface.
@group(9) @binding(51) var<storage,read_write> paceOut:array<vec4i>;
@group(9) @binding(52) var<storage,read> paces:array<vec4i>;
const paceUnit=256.;
fn paceOf(motion:vec2f,id:f32)->vec2i{
  return vec2i(clamp(motion,vec2f(-4000.),vec2f(4000.))*paceUnit)+select(0,i32(1e8),id==1.);
}
@compute @workgroup_size(16,8) fn surface(@builtin(global_invocation_id) tid:vec3u,@builtin(local_invocation_index) lane:u32){
  let t=shadeQuad(tid.xy,0u);
  packTexel(tid.y*u32(f.size.x)+tid.x,t);
  let m=paceOf(t.normal.zw,t.point.w);
  let open=t.point.w==0.;
  let lo=subgroupMin(select(m,vec2i(i32(-1e9)),open));
  let hi=subgroupMax(select(m,vec2i(i32(1e9)),open));
  if (lane&31u)==0u{
    let tile=tid.xy/vec2u(16u,8u);
    paceOut[(tile.y*(u32(f.size.x)/16u)+tile.x)*4u+(lane>>5u)]=vec4i(lo,hi);
  }
}
// The shutter reaches 17.3 pixels. Within the bounds of the blocks around it
// every tap that moves with the pixel counts fully and needs no surface test.
// Each warp handles its quarter alone. Quarters without motion are finished:
// the temporal pass has already written them to the screen.
fn paceSpread(motion:vec2f,id:f32,pace:vec4i)->f32{
  let m=vec2f(paceOf(motion,id));
  return (length(max(m-vec2f(pace.xy),vec2f(pace.zw)-m))+2.)/paceUnit;
}
@compute @workgroup_size(16,8) fn shutter(@builtin(global_invocation_id) tid:vec3u,@builtin(local_invocation_index) lane:u32){
  let tile=vec2i(tid.xy/vec2u(16u,8u));
  let wide=i32(f.size.x)/16;let high=(i32(f.size.y)+7)/8;
  let own=paces[(tile.y*wide+tile.x)*4+i32(lane>>5u)];
  let shift=select(0,i32(1e8),own.x>i32(5e7));
  let most=max(vec2f(shift-own.xy),vec2f(own.zw-shift))*(f.controls.w/paceUnit);
  let calm=all(most<vec2f(.35));
  if calm&&f.controls.z<=0.{return;}
  var lo=vec2i(i32(2e9));var hi=vec2i(i32(-2e9));
  if !calm{
    for(var i=lane&31u;i<140u;i+=32u){ // 5x7 blocks of four quarters
      let k=i>>2u;
      let t=tile+vec2i(i32(k%5u)-2,i32(k/5u)-3);
      if all(t>=vec2i(0))&&t.x<wide&&t.y<high{
        let b=paces[(t.y*wide+t.x)*4+i32(i&3u)];
        lo=min(lo,b.xy);hi=max(hi,b.zw);
      }
    }
    lo=subgroupMin(lo);hi=subgroupMax(hi);
  }
  if tid.y>=u32(f.size.y){return;}
  screenOut[tid.y*u32(f.size.x)+tid.x]=pack4x8unorm(shutterPresent(vec4f(vec2f(tid.xy)+.5,0.,1.),vec4i(lo,hi)).bgra);
}
@group(9) @binding(53) var<storage,read_write> screenOut:array<u32>;

// One bit per effect that touches this 16x8 tile.
var<workgroup> tileBits:array<atomic<u32>,13>;
fn binEffects(lane:u32,tile:vec2u){
  let count=arrayLength(&quads);
  if lane<binWords{atomicStore(&tileBits[lane],0u);}
  workgroupBarrier();
  if count==0u{return;}
  let half=vec2f(16.,8.)/f.size.xy;
  let center=((vec2f(tile)+.5)*vec2f(16.,8.)/f.size.xy*2.-1.)*vec2f(1.,-1.);
  var i=lane;
  while i<count{
    let origin=quads[i].origin;let extent=quads[i].extent;
    let d=center-origin;
    if all(abs(d)<=extent+half){
      let m=quads[i].inverse;
      let uv=vec2f(dot(m.xy,d),dot(m.zw,d));
      let pad=vec2f(dot(abs(m.xy),half),dot(abs(m.zw),half));
      if all(abs(uv)<=1.+pad){atomicAdd(&tileBits[i>>5u],1u<<(i&31u));}
    }
    i+=128u;
  }
  workgroupBarrier();
}
struct Both{low:vec4f,high:vec4f}
fn over(s:vec4f,c:vec4f)->vec4f{return vec4f(s.rgb+c.rgb*(1.-s.a),c.a*(1.-s.a));}
// Particles have one value per pixel. Only their distance to the surface
// behind differs between the samples, so one evaluation serves both when
// they see the same surface. Pulses and scars depend on the surface itself.
fn blend(q:vec2u,low:Texel,high:Texel,same:bool,under:Both)->Both{
  var c=under;
  let ndc=((vec2f(q)+.5)/f.size.xy*2.-1.)*vec2f(1.,-1.);
  let at=vec2f(q)+.5;
  let words=(arrayLength(&quads)+31u)/32u;
  var w=0u;
  while w<words{
    var bits=atomicLoad(&tileBits[w]);
    while bits!=0u{
      let index=w*32u+firstTrailingBit(bits);
      bits&=bits-1u;
      let e=quads[index];
      let d=ndc-e.origin;
      let uv=vec2f(dot(e.inverse.xy,d),dot(e.inverse.zw,d));
      if all(abs(uv)<=vec2f(1.)){
        let kind=u32(effects[index].velocity.w);
        let shared=same&&kind!=0u&&kind!=6u&&kind!=7u;
        let a=quadColor(EffectVertex(vec4f(at,0.,1.),uv,index,e.center.w,e.center.xyz,e.normal.xyz,e.incident.xyz),low);
        var b=a;
        if !shared{b=quadColor(EffectVertex(vec4f(at+vec2f(0.,f.size.y),0.,1.),uv,index,e.center.w,e.center.xyz,e.normal.xyz,e.incident.xyz),high);}
        c=Both(over(a,c.low),over(b,c.high));
      }
    }
    w++;
  }
  return c;
}
// The reflection filter reads the half-resolution rays around each pixel. A
// 16x8 block needs only 10x6 of them, so each is fetched and unpacked once.
var<workgroup> cellRay:array<vec4f,60>;    // radiance and visibility, 0 = missing
var<workgroup> cellPoint:array<vec4f,60>;  // position, object id + 1
var<workgroup> cellNormal:array<vec4f,60>; // normal, glossy
fn rayCell(uv:vec2i,q:vec2i)->u32{
  let c=((uv+2)>>vec2u(1u))-((q>>vec2u(4u,3u))<<vec2u(3u,2u));
  return u32(c.y*10+c.x);
}
fn loadCells(lane:u32,tile:vec2u){
  if lane<60u{
    let c=vec2i(tile)*vec2i(8,4)+vec2i(i32(lane%10u),i32(lane/10u))-1;
    let uv=c*2+phaseOffset();
    var ray=vec4f(0);
    if all(c>=vec2i(0))&&inside(uv){
      ray=textureLoad(rayMap,c,0);
      cellPoint[lane]=loadPoint(uv,0);
      cellNormal[lane]=vec4f(unpackNormal(loadNormal(uv,0).xy),reflectivity(loadGloss(uv,0)));
    }
    cellRay[lane]=ray;
  }
}
fn contactAt(q:vec2i,id:f32,offset:i32)->f32{
  if id==0.{return 1.;}
  if id==1.{return viewmodelContact(q,offset);}
  return contact(q);
}
fn hazed(c:vec4f,h:vec4f)->vec4f{return vec4f(c.rgb*(1.-h.a)+h.rgb,c.a);}
@compute @workgroup_size(16,8) fn light(@builtin(global_invocation_id) tid:vec3u,@builtin(local_invocation_index) lane:u32){
  let q=vec2i(tid.xy);
  loadCells(lane,tid.xy/vec2u(16u,8u));
  binEffects(lane,tid.xy/vec2u(16u,8u));
  let rays=reconstruct(vec4f(vec2f(tid.xy)+.5,0.,1.));
  textureStore(reflectionOut,q,rays);
  let low=Texel(loadPoint(q,0),loadNormal(q,0),loadBase(q,0),loadIrradiance(q,0));
  let up=q+vec2i(0,i32(f.size.y));
  let high=shadeQuad(tid.xy,1u);
  // Both samples on one surface share what varies slowly: haze, contact
  // occlusion, particles.
  let za=distance(low.point.xyz,f.eye.xyz);let zb=distance(high.point.xyz,f.eye.xyz);
  let same=low.point.w==high.point.w&&abs(za-zb)<.01*za;
  let haze=hazeAt(low.point);
  var other=haze;
  if !same{other=hazeAt(high.point);}
  let near=contactAt(q,low.point.w,0);
  var beside=near;
  if !same{beside=contactAt(up,high.point.w,i32(f.size.y));}
  let c=blend(tid.xy,low,high,same,Both(hazed(compositeAt(q,low,rays,near),haze),hazed(compositeAt(up,high,rays,beside),other)));
  lightOut[tid.y*u32(f.size.x)+tid.x]=vec2u(packLight(c.low.rgb,min(c.low.a,c.high.a)<.996),packLight(c.high.rgb,rays.a<0.));
}

// The 25 bilinear taps of the bright pass fall on texel centers or edges:
// eight texels per axis in groups of 2,1,2,1,2.
struct Pair{a:vec3f,b:vec3f}
fn bright(q:vec2i)->Pair{
  let w=lights[cellIndex(clamp(q,vec2i(0),vec2i(f.size.xy)-1))];
  return Pair(unpackLight(w.x),unpackLight(w.y));
}
fn brightRow(q:vec2i,wide:bool)->Pair{
  var l=bright(q);
  if wide {let r=bright(q+vec2i(1,0));l=Pair((l.a+r.a)*.5,(l.b+r.b)*.5);}
  return l;
}
@compute @workgroup_size(16,8) fn glare(@builtin(global_invocation_id) tid:vec3u){
  let size=textureDimensions(glowOut);
  if any(tid.xy>=size){return;}
  let o=vec2i(tid.xy)*4;
  var c=vec3f(0);
  for(var j=-2;j<=2;j++){for(var i=-2;i<=2;i++){
    let x=o.x+select(select(select(4,3,i==1),1,i==0),select(0,-2,i==-2),i<0);
    let y=o.y+select(select(select(4,3,j==1),1,j==0),select(0,-2,j==-2),j<0);
    var t=brightRow(vec2i(x,y),(i&1)==0);
    if (j&1)==0 {let u=brightRow(vec2i(x,y+1),(i&1)==0);t=Pair((t.a+u.a)*.5,(t.b+u.b)*.5);}
    c+=(max(vec3f(0),t.a-.85)+max(vec3f(0),t.b-.85))*(exp(-.46*f32(i*i+j*j))*.5);
  }}
  textureStore(glowOut,vec2i(tid.xy),vec4f(c*.148,1.));
}
// The lens halo is far smoother than a pixel, so half resolution suffices.
@compute @workgroup_size(16,8) fn halo(@builtin(global_invocation_id) tid:vec3u){
  let size=textureDimensions(haloOut);
  if any(tid.xy>=size){return;}
  let uv=(vec2f(tid.xy)+.5)/vec2f(size);
  var sum=vec3f(0);
  for(var j=-2;j<=2;j++){for(var i=-2;i<=2;i++){
    let o=vec2f(f32(i),f32(j));
    sum+=textureSampleLevel(glow,linear,uv+o*2.3/f.size.xy,0.).rgb*exp(-.53*dot(o,o));
  }}
  var wing=vec3f(0);
  for(var i=1;i<=8;i++){
    let t=f32(i);
    let offset=vec2f((.0035+.00088*t)*t,0.);
    let pair=textureSampleLevel(glow,linear,uv-offset,0.).rgb+
             textureSampleLevel(glow,linear,uv+offset,0.).rgb;
    wing+=max(pair-.18,vec3f(0.))*exp(-.34*t);
  }
  textureStore(haloOut,vec2i(tid.xy),vec4f(sum+wing*vec3f(.13,.21,.28),1.));
}
fn warpedLight(at:vec2f,layer:u32)->vec3f{
  let p=at*f.size.xy-.5;
  let b=floor(p);let t=p-b;let q=vec2i(b);
  let hi=vec2i(f.size.xy)-1;
  let a0=lights[cellIndex(clamp(q,vec2i(0),hi))];let a1=lights[cellIndex(clamp(q+vec2i(1,0),vec2i(0),hi))];
  let b0=lights[cellIndex(clamp(q+vec2i(0,1),vec2i(0),hi))];let b1=lights[cellIndex(clamp(q+vec2i(1,1),vec2i(0),hi))];
  let low=layer==0u;
  return mix(mix(unpackLight(select(a0.y,a0.x,low)),unpackLight(select(a1.y,a1.x,low)),t.x),
             mix(unpackLight(select(b0.y,b0.x,low)),unpackLight(select(b1.y,b1.x,low)),t.x),t.y);
}
fn tone(q:vec2i)->vec4f{
  let pixel=vec2f(q)+.5;
  let warp=pressureWarp(pixel/f.size.xy);
  let uv=pixel/f.size.xy+warp.xy;
  let halo=textureSampleLevel(haloMap,linear,uv,0.).rgb*bloomScale;
  let r=uv-.5;
  let exposure=f.size.w*exposureBias/(1.+lensFalloff*dot(r,r));
  let bent=f.controls.y>0. && any(warp!=vec3f(0));
  let w=lights[cellIndex(q)];
  var sum=vec3f(0);
  var disagreement=0.;
  for(var i=0u;i<2u;i++){
    var hdr=unpackLight(select(w.y,w.x,i==0u));
    if bent {hdr=warpedLight(uv,i);}
    if warp.z>0. {hdr+=warp.z*(hdr+vec3f(.025,.018,.013)*lum(hdr));}
    hdr+=halo;
    let sampleColor=displayCurve(hdr*exposure);
    if i==1u {disagreement=abs(lum(sum-sampleColor));}
    sum+=sampleColor;
  }
  let overlay=(w.x&0x40000u)!=0u || any(abs(warp.xy)*f.size.xy>vec2f(.25));
  return vec4f(sum*.5,select(disagreement,-2.,overlay));
}
// Tone mapping and the learned temporal filter share one 32x32 tile with a
// one-pixel apron, so the display image never leaves the shared memory.
fn loadTone(origin:vec2i,q:vec2i,mip:i32)->vec4f{
  let l=q-origin;
  return toned[u32(l.y*34+l.x)];
}
@compute @workgroup_size(1024) fn resolveTile(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) group:vec3u){
  let origin=vec2i(group.xy)*32-1;
  let size=vec2i(f.size.xy);
  let at=vec2i(i32(morton(lane)),i32(morton(lane>>1u)));
  let q=origin+1+at;
  if all(q<size){toned[u32((at.y+1)*34+at.x+1)]=tone(q);}
  if lane<128u{
    let side=lane>>5u;let t=i32(lane&31u)+1;
    let e=select(select(select(vec2i(33,t),vec2i(0,t),side==2u),vec2i(t,33),side==1u),vec2i(t,0),side==0u);
    let p=origin+e;
    if all(p>=vec2i(0))&&all(p<size){toned[u32(e.y*34+e.x)]=tone(p);}
  }
  workgroupBarrier();
  if any(q>=size){return;}
  let shown=learnedTemporal(vec4f(vec2f(q)+.5,0.,1.),origin);
  textureStore(stableOut,q,shown);
  // Through the precision of the history, as the shutter would read it.
  let kept=bitcast<vec3f>(bitcast<vec3u>(shown.bgr)&vec3u(0xffffe000u));
  screenOut[cellIndex(q)]=pack4x8unorm(vec4f(kept,1.));
}
fn morton(x:u32)->u32{
  return (x&1u)|((x>>1u)&2u)|((x>>2u)&4u)|((x>>3u)&8u)|((x>>4u)&16u);
}

// Light transport over the vertices. Between lighting changes only the
// vertices gathered in this frame exchange energy. The others keep their
// previous value in place, so nothing is copied for them.
@group(9) @binding(50) var<storage,read> everyone:array<u32>; // length > 0: a full exchange ran
@compute @workgroup_size(64) fn exchangeSome(@builtin(global_invocation_id) tid:vec3u){
  exchangeVertex(gatherJob(tid.x,f.gi.x,true).x);
}
fn indirectAt(i:u32,obs:Observation)->vec4f{
  if obs.powers==0u {return vec4f(0);}
  if arrayLength(&everyone)>0u||obs.irradiance.w==f32(f.gi.x){return incoming[i];}
  return previousIndirect[i];
}
@compute @workgroup_size(64) fn vertexStage(@builtin(global_invocation_id) tid:vec3u){
  if tid.x>=arrayLength(&mesh){return;}
  estimateVertex(tid.x);
  transformVertex(tid.x);
}

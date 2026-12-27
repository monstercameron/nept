// Primary visibility and G-buffer shading. Appended to the captured range
// module. These passes replace the fixed-function vertex and raster stages.
// 64 bytes: clip.xyw and the shadow share (below zero = relit), p, n,
// previous clip.xyw, irradiance.
struct RasterVertex{a:vec4f,b:vec4f,c:vec4f,d:vec4f}
@group(9) @binding(0) var<storage,read_write> rasterOut:array<RasterVertex>;
@group(9) @binding(1) var<storage,read> raster:array<RasterVertex>;
@group(9) @binding(2) var<storage,read> corners:array<u32>;
@group(9) @binding(3) var<storage,read_write> visOut:array<u32>;
@group(9) @binding(4) var<storage,read> vis:array<u32>;
@group(9) @binding(5) var outPosition:texture_storage_2d<rgba16float,write>;
@group(9) @binding(6) var outNormal:texture_storage_2d<rgba16float,write>;
@group(9) @binding(7) var outBase:texture_storage_2d<rgba16float,write>;
@group(9) @binding(8) var outIrradiance:texture_storage_2d<rgba16float,write>;
@group(9) @binding(9) var outDepth:texture_storage_2d<r32float,write>;
@group(9) @binding(10) var<storage,read_write> skinnedOut:array<vec4f>;
@group(9) @binding(11) var<storage,read_write> instancesOut:array<u32>;
@group(9) @binding(12) var<storage,read> instanceInfo:array<vec4u>;
@group(9) @binding(13) var outGun:texture_storage_2d<r32float,write>;

fn unpackJoints(x:u32)->vec4u{return (vec4u(x)>>vec4u(0,8,16,24))&vec4u(255);}

// Skinned viewmodel in the space ahead of f.weapon, so sway stays rigid.
@compute @workgroup_size(64) fn skin(@builtin(global_invocation_id) tid:vec3u){
  // The viewmodel owns vertices 0..31372 and 174891..175706.
  let i=select(tid.x,tid.x+143424u,tid.x>=31424u);
  if i>=arrayLength(&mesh){return;}
  let v=mesh[i];
  if v.p.w!=0.{return;}
  let m=skinMatrix(unpackJoints(v.skin.x),unpack4x8unorm(v.skin.y));
  skinnedOut[i]=vec4f(vec4f(v.p.xyz,1)*m,0.);
}

@compute @workgroup_size(64) fn transform(@builtin(global_invocation_id) tid:vec3u){
  let i=tid.x;
  if i>=arrayLength(&mesh){return;}
  let v=mesh[i];
  let s=draw(Vertex(v.p,v.n,v.uv,unpackJoints(v.skin.x),unpack4x8unorm(v.skin.y)),i,0u);
  let clip=vec4f(s.clip.xy+samplePosition(0u)*vec2f(2.,-2.)/f.size.xy*s.clip.w,s.clip.zw);
  rasterOut[i]=RasterVertex(vec4f(clip.xyw,select(s.irradiance.w,-1.-s.irradiance.w,s.relit>0.)),vec4f(s.p,s.n.x),
    vec4f(s.n.yz,s.previous.xy),vec4f(s.previous.w,s.irradiance.rgb));
}

// OptixInstance records: 3x4 transform, id, sbt, mask, flags, handle.
// The structure is centered on the eye. The viewmodel is one more instance,
// shrunk a hundredfold about the eye: every camera ray meets it before the
// world, as its compressed depth range had it, and mask 2 hides it from the
// light transport.
fn eyeCentered(p:vec3f)->vec3f{return p-f.eye.xyz;}
const weaponScale=.01;
@compute @workgroup_size(64) fn instances(@builtin(global_invocation_id) tid:vec3u){
  let i=tid.x;
  if i>=arrayLength(&instanceInfo){return;}
  let info=instanceInfo[i]; // object, first triangle, handle
  let o=objects[info.x];
  var m=mat4x4f(o.m[0],o.m[1],o.m[2],o.m[3]-vec4f(f.eye.xyz,0.));
  if info.x==0u {
    let w=f.weapon;let s=weaponScale;
    m=mat4x4f(f.camera*vec4f(w[0].xyz*s,0.),f.camera*vec4f(w[1].xyz*s,0.),f.camera*vec4f(w[2].xyz*s,0.),f.camera*vec4f(w[3].xyz*s,0.));
  }
  for(var r=0u;r<3u;r++){for(var c=0u;c<4u;c++){
    instancesOut[i*20u+r*4u+c]=bitcast<u32>(m[c][r]);
  }}
  instancesOut[i*20u+12u]=info.y|(info.x<<18u); // first triangle and object
  instancesOut[i*20u+13u]=0u;
  instancesOut[i*20u+14u]=select(0u,select(1u,2u,info.x==0u),o.tint.w>=.5);
  instancesOut[i*20u+15u]=0u;
  instancesOut[i*20u+16u]=info.z;
  instancesOut[i*20u+17u]=info.w;
}

// Replaced by the raygen target: nearest triangle, or 0xffffffff.
fn worldHit(o:vec3f,d:vec3f,near:f32,far:f32)->u32{return 0xffffffffu;}
fn weaponHit(o:vec3f,d:vec3f,near:f32,far:f32)->u32{return 0xffffffffu;}

fn weaponRay(ray:vec3f)->vec3f{
  let w=f.weapon;
  return vec3f(dot(w[0].xyz,ray),dot(w[1].xyz,ray),dot(w[2].xyz,ray))/dot(w[0].xyz,w[0].xyz);
}
@compute @workgroup_size(1) fn primary(@builtin(global_invocation_id) tid:vec3u){
  let wide=u32(f.size.x);
  let index=tid.y*wide+tid.x;
  let layer=tid.y/u32(f.size.y);
  let pixel=vec2f(tid.xy)+.5+samplePosition(layer)-vec2f(0,f32(layer)*f.size.y);
  let plane=(pixel/f.size.xy-.5)*vec2f(2.,-2.)/vec2f(f.lens[0].x,f.lens[1].y);
  let local=vec3f(plane,f.lens[2].w);
  if objects[0].tint.w>=.5 {
    let hit=weaponHit(-weaponRay(f.weapon[3].xyz),weaponRay(local),.03,60.);
    if hit!=0xffffffffu {visOut[index]=hit;return;}
  }
  let ray=(f.camera*vec4f(local,0.)).xyz;
  visOut[index]=worldHit(f.eye.xyz,ray,.03,200.);
}

fn quadRead(x:u32,lane:u32)->u32{return x;}

// Change of the surface point and its texture coordinates to the next pixel.
// mate: whether the quad neighbors in x and y lie on the same triangle.
struct Footprint{px:vec3f,py:vec3f,ux:vec2f,uy:vec2f,mate:vec2u}
struct Shaded{g:GBuffer,z:f32}
fn shadeTriangle(tri:u32,covered:bool,q:vec2u,ndc:vec2f,mate:vec2u)->Shaded{
  let i=corners[tri*3u];let j=corners[tri*3u+1u];let k=corners[tri*3u+2u];
  let a=raster[i];let b=raster[j];let c=raster[k];
  // Solve ndc*w = a + wb*(b-a) + wc*(c-a) with everything measured from the
  // point of the pixel ray beside a. This stays accurate from one-pixel
  // triangles to thirty-meter walls, where edge functions cancel.
  let ew=vec2f(b.a.z,c.a.z)-a.a.z;
  let eb=(b.a.xy-a.a.xy)-ndc*ew.x;
  let ec=(c.a.xy-a.a.xy)-ndc*ew.y;
  let to=ndc*a.a.z-a.a.xy;
  let area=eb.x*ec.y-eb.y*ec.x;
  let scale=1./select(area,1e-20,abs(area)<1e-20);
  var wb=(to.x*ec.y-to.y*ec.x)*scale;var wc=(eb.x*to.y-eb.y*to.x)*scale;
  // A ray can graze a sliver with no projected area. Keep covered pixels
  // inside their triangle, only helper pixels extrapolate.
  if covered{
    wb=clamp(wb,0.,1.);wc=clamp(wc,0.,1.-wb);
  }
  let depth=a.a.z+wb*ew.x+wc*ew.y;
  // Exact differences to the neighbor in the quad. Lanes on the far side
  // look back, so all four agree like fixed-function derivatives.
  let step=vec2f(2.,-2.)/f.size.xy;
  let side=(vec2f(1.)-2.*vec2f(q&vec2u(1u)))*step;
  let sx=depth*step.x/(area-side.x*(ew.x*ec.y-eb.y*ew.y));
  let sy=depth*step.y/(area-side.y*(eb.x*ew.y-ew.x*ec.x));
  let bx=ec.y*sx;let cx=-eb.y*sx;
  let by=-ec.x*sy;let cy=eb.x*sy;
  let ab=b.b.xyz-a.b.xyz;let ac=c.b.xyz-a.b.xyz;
  let p=a.b.xyz+ab*wb+ac*wc;
  let ta=mesh[i].uv;let tb=mesh[j].uv-ta;let tc=mesh[k].uv-ta;
  let an=vec3f(a.b.w,a.c.xy);
  let n=an+(vec3f(b.b.w,b.c.xy)-an)*wb+(vec3f(c.b.w,c.c.xy)-an)*wc;
  let share=vec3f(reflectivity(a.a.w),reflectivity(b.a.w),reflectivity(c.a.w));
  let light=vec4f(a.d.yzw+(b.d.yzw-a.d.yzw)*wb+(c.d.yzw-a.d.yzw)*wc,share.x+(share.y-share.x)*wb+(share.z-share.x)*wc);
  let relit=(1.-wb-wc)*f32(a.a.w<0.)+wb*f32(b.a.w<0.)+wc*f32(c.a.w<0.);
  let ap=vec3f(a.c.zw,a.d.x);
  let previous=ap+(vec3f(b.c.zw,b.d.x)-ap)*wb+(vec3f(c.c.zw,c.d.x)-ap)*wc;
  let g=Footprint(ab*bx+ac*cx,ab*by+ac*cy,tb*bx+tc*cx,tb*by+tc*cy,mate);
  return Shaded(geometry(Surface(vec4f(vec2f(q)+.5,0.,depth),p,n,ta+tb*wb+tc*wc,u32(mesh[i].p.w),light,vec4f(previous.xy,0.,previous.z),relit),g),0.);
}
@compute @workgroup_size(16,8) fn shade(@builtin(global_invocation_id) tid:vec3u){
  let q=tid.xy;
  let wide=u32(f.size.x);
  let layer=q.y/u32(f.size.y);
  let own=vis[q.y*wide+q.x];
  let pixel=vec2f(q)+.5+samplePosition(layer)-vec2f(0,f32(layer)*f.size.y);
  let ndc=(pixel/f.size.xy-.5)*vec2f(2.,-2.);
  var out=GBuffer(vec4f(0),vec4f(0),vec4f(0),vec4f(0));
  var depth=1.;
  var k=0u;
  // Shade each distinct triangle of the 2x2 quad over all four pixels, so
  // derivatives match fixed-function helper invocations.
  while k<4u {
    let tri=quadRead(own,k);
    var fresh=tri!=0xffffffffu;
    if k>0u {fresh=fresh&&tri!=quadRead(own,0u);}
    if k>1u {fresh=fresh&&tri!=quadRead(own,1u);}
    if k>2u {fresh=fresh&&tri!=quadRead(own,2u);}
    if fresh {
      let s=shadeTriangle(tri,tri==own,q,ndc,vec2u(1u));
      if tri==own {out=s.g;depth=s.z;}
    }
    k++;
  }
  textureStore(outPosition,vec2i(q),out.p);
  textureStore(outNormal,vec2i(q),out.n);
  textureStore(outBase,vec2i(q),out.surface);
  textureStore(outIrradiance,vec2i(q),out.irradiance);
  textureStore(outDepth,vec2i(q),vec4f(depth));
}

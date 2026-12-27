// Transient effects without the raster pipeline: lit once per quad by a ray
// program, binned to 16x8 tiles, then blended in submission order.
struct EffectQuad{
  inverse:vec4f,             // rows taking clip position to quad uv
  origin:vec2f,extent:vec2f, // center and half size in clip space
  center:vec4f,normal:vec4f,incident:vec4f, // center.w = view depth
}
@group(9) @binding(20) var<storage,read_write> quadsOut:array<EffectQuad>;
@group(9) @binding(21) var<storage,read> quads:array<EffectQuad>;
@group(9) @binding(22) var<storage,read_write> binsOut:array<u32>;
@group(9) @binding(23) var<storage,read> bins:array<u32>;
@group(9) @binding(24) var sceneLayer:texture_storage_2d<rgba16float,read_write>;
const binWords=13u;

fn quadColor(s:EffectVertex)->vec4f{return vec4f(0);} // transientColor, discard = no change
fn weaponDepth(o:vec3f,d:vec3f,near:f32,far:f32)->f32{return -1.;}

@compute @workgroup_size(1) fn gunMap(@builtin(global_invocation_id) tid:vec3u){
  let side=f32(textureDimensions(outGun).x);
  let at=((vec2f(tid.xy)+.5)*2./side-1.)*vec2f(1.,-1.)/.68;
  let d=vec3f(at,-1.);
  let o=effects[0].center.xyz-f.eye.xyz;
  let local=vec3f(dot(o,f.camera[0].xyz),dot(o,f.camera[1].xyz),dot(o,f.camera[2].xyz));
  let t=weaponDepth(weaponRay(local-f.weapon[3].xyz),weaponRay(d),.025,40.);
  textureStore(outGun,vec2i(tid.xy),vec4f(select(1.,(t-.025)/max(t,.025),t>0.)));
}
@compute @workgroup_size(1) fn effectSetup(@builtin(global_invocation_id) tid:vec3u){
  let a=effectQuad(0u,tid.x,true);
  let b=effectQuad(1u,tid.x,false);let c=effectQuad(2u,tid.x,false);
  let u=(b.clip.xy-a.clip.xy)*.5;let v=(c.clip.xy-a.clip.xy)*.5;
  let det=u.x*v.y-u.y*v.x;
  let valid=abs(det)>1e-14;
  let r=select(0.,1./det,valid);
  quadsOut[tid.x]=EffectQuad(vec4f(v.y,-v.x,-u.y,u.x)*r,a.clip.xy+u+v,select(vec2f(-9.),abs(u)+abs(v),valid),
    vec4f(a.center,a.depth),vec4f(a.normal,0.),vec4f(a.incident,0.));
}
@compute @workgroup_size(64) fn effectBins(@builtin(global_invocation_id) tid:vec3u){
  let wide=u32(f.size.x)/16u;let high=u32(f.size.y+7.)/8u;
  if tid.x>=wide*high{return;}
  let tile=vec2f(f32(tid.x%wide),f32(tid.x/wide));
  let half=vec2f(16.,8.)/f.size.xy;
  let center=((tile+.5)*vec2f(16.,8.)/f.size.xy*2.-1.)*vec2f(1.,-1.);
  let count=arrayLength(&quads);
  for(var w=0u;w<binWords;w++){
    var bits=0u;
    let first=w*32u;
    let last=min(count,first+32u);
    var i=first;
    while i<last{
      let q=quads[i];
      let d=center-q.origin;
      if all(abs(d)<=q.extent+half){
        let uv=vec2f(dot(q.inverse.xy,d),dot(q.inverse.zw,d));
        let pad=vec2f(dot(abs(q.inverse.xy),half),dot(abs(q.inverse.zw),half));
        if all(abs(uv)<=1.+pad){bits|=1u<<(i-first);}
      }
      i++;
    }
    binsOut[tid.x*binWords+w]=bits;
  }
}
fn effectsAt(q:vec2u,under:vec4f)->vec4f{
  var c=under;
  let layer=q.y/u32(f.size.y);
  let y=q.y-layer*u32(f.size.y);
  let tile=(y/8u)*(u32(f.size.x)/16u)+q.x/16u;
  let ndc=((vec2f(f32(q.x),f32(y))+.5)/f.size.xy*2.-1.)*vec2f(1.,-1.);
  let words=(arrayLength(&quads)+31u)/32u;
  var w=0u;
  while w<words{
    var bits=bins[tile*binWords+w];
    while bits!=0u{
      let index=w*32u+firstTrailingBit(bits);
      bits&=bits-1u;
      let e=quads[index];
      let d=ndc-e.origin;
      let uv=vec2f(dot(e.inverse.xy,d),dot(e.inverse.zw,d));
      if all(abs(uv)<=vec2f(1.)){
        let s=quadColor(EffectVertex(vec4f(vec2f(q)+.5,0.,1.),uv,index,e.center.w,e.center.xyz,e.normal.xyz,e.incident.xyz));
        c=vec4f(s.rgb+c.rgb*(1.-s.a),c.a*(1.-s.a));
      }
    }
    w++;
  }
  return c;
}
@compute @workgroup_size(16,8) fn effectBlend(@builtin(global_invocation_id) tid:vec3u){
  let tile=((tid.y%u32(f.size.y))/8u)*(u32(f.size.x)/16u)+tid.x/16u;
  let words=(arrayLength(&quads)+31u)/32u;
  var any=0u;var w=0u;
  while w<words{any|=bins[tile*binWords+w];w++;}
  if any==0u{return;}
  let c=effectsAt(tid.xy,textureLoad(sceneLayer,vec2i(tid.xy)));
  textureStore(sceneLayer,vec2i(tid.xy),c);
}

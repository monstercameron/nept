// Native training only. Capture all candidates presented to the reflection
// network, the reprojected predecessor index and an independent ray integral.
struct ReflectionRow {fresh:vec2u,local:vec2u,wide:vec2u,history:vec2u,truth:vec2u,pixel:u32,prior:u32}
@group(0) @binding(26) var<storage,read_write> samples:array<ReflectionRow>;
fn recordShadow(q:vec2i,p:vec3f,n:vec3f,a:vec4f,b:vec4f,s:f32)->f32{return s;}
fn halves(c:vec3f,a:f32)->vec2u{return vec2u(pack2x16float(c.xy),pack2x16float(vec2f(c.z,a)));}
fn recordReflection(q:vec2i,p:vec3f,n:vec3f,cell:vec2i,valid:bool,
                    fresh:vec3f,local:vec3f,wide:vec3f,previous:vec3f,
                    raw:f32,mass:f32,sd:f32,motion:f32,nearMass:f32){
  let count=f.gi.z;
  if count==0u{return;}
  let rough=materialRoughness(textureLoad(irradianceMap,q,0).a);
  let width=u32(f.size.x);
  let i=u32(q.y)*width+u32(q.x);
  let seed=7u*i+317u;
  let shift=vec3f(random01(seed),random01(seed+3u),random01(seed+6u));
  let spec=reflect(normalize(p-f.eye.xyz),n);
  var color=vec3f(0.);
  let inv=1./f32(count);
  for(var j=0u;j<count;j++){
    let u=vec3f((f32(j)+.5)*inv,f32(reverseBits(j))*2.32830644e-10,f32(j)*.61803399);
    let dir=normalize(spec+rough*rough*(fract(u+shift)-.5));
    color+=rayColor(rangeHit(p+n*.009,dir,30.,false));
  }
  let prevIndex=select(0u,u32(cell.y)*width+u32(cell.x)+1u,valid);
  samples[i]=ReflectionRow(halves(fresh,select(-rough,rough,raw>0.)),
    halves(local,mass),halves(wide,sd),halves(previous,motion),
    halves(color*inv,nearMass),i+1u,prevIndex);
}

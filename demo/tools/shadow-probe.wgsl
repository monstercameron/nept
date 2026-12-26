// Native training/evaluation only. Independently integrate the footprint
// of the same strip with a stratified square grid, using current geometry.
struct Record {a:vec4f,b:vec4f,values:vec4f}
@group(0) @binding(26) var<storage,read_write> records:array<Record>;
fn recordShadow(q:vec2i,p:vec3f,n:vec3f,a:vec4f,b:vec4f,s:f32)->f32{
  var estimate=s;
  if f.gi.w==2u {
    let age=f32(f.gi.x);
    estimate=mix(a.x,a.z,a.w*min(.9,age/(age+1.)));
  }
  let grid=f.gi.z;
  if grid==0u{return estimate;}
  let i=u32(q.y)*u32(f.size.x)+u32(q.x);
  let share=stripShare(textureLoad(irradianceMap,q,0).a);
  var total=0.;
  for(var y=0u;y<grid;y++){
    for(var x=0u;x<grid;x++){
      let offset=(vec2f(f32(x),f32(y))+.5)/f32(grid)-.5;
      total+=stripShadow(p,normalize(n),offset,share);
    }
  }
  let uv=vec2f(q)+.5+textureLoad(normalMap,q,0).zw;
  let cell=clamp(vec2i(uv),vec2i(0),vec2i(f.size.xy)-1);
  let prev=cell.y*i32(f.size.x)+cell.x;
  let truth=total/f32(grid*grid);
  records[i]=Record(a,b,vec4f(truth,estimate,f32(i+1u),f32(prev)));
  return select(estimate,truth,f.gi.w==1u);
}

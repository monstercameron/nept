// Dense visibility oracle for a frozen camera. The production pipeline does
// not bind the recording buffer or execute these extra area-light samples.
@group(0) @binding(26) var<storage,read_write> shadows:array<u32>;
fn recordShadow(q:vec2i,p:vec3f,n:vec3f,a:vec4f,b:vec4f,s:f32)->f32{
  let grid=f.gi.z;
  if grid==0u{return s;}
  var sum=0.;
  if grid>1u{
    let share=stripShare(textureLoad(irradianceMap,q,0).a);
    for(var y=0u;y<grid;y++){
      for(var x=0u;x<grid;x++){
        let uv=(vec2f(f32(x),f32(y))+.5)/f32(grid);
        sum+=stripShadow(p,n,uv-.5,share);
      }
    }
  }
  // Offset the prediction by one so a zero word means no shadow receiver.
  let i=u32(q.y)*u32(f.size.x)+u32(q.x);
  shadows[i]=pack2x16float(vec2f(1.+s,sum/f32(grid*grid)));
  return s;
}

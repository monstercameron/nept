// Both poses share one local BVH. Only compare the moving blocker here.
// The fresh shadow below accounts for all other blockers in the room.
@group(0) @binding(26) var<storage,read> swept:array<BoxNode>;

fn blockedBy(tag:u32,m:mat4x4f,origin:vec3f,delta:vec3f)->bool{
  let rot=transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz));
  let o=rot*(origin-m[3].xyz);
  let d=rot*delta;
  let rd=reciprocal(d);
  var j=tag>>7u;
  let end=u32(nodes[j].lo.w);
  while j<end {
    let box=nodes[j];
    if !boxHit(box,o,rd,1.){j=u32(box.lo.w);continue;}
    j++;
    let leaf=u32(box.hi.w);
    let first=leaf>>3u;
    for(var i=first;i<first+(leaf&7u);i++){
      let tri=faces[i];
      let crossD=cross(d,tri.h.xyz);
      let det=dot(tri.e.xyz,crossD);
      if abs(det)<1e-9{continue;}
      let off=o-tri.p.xyz;
      let u=dot(off,crossD)/det;
      if u<0.||u>1.{continue;}
      let w=cross(off,tri.e.xyz);
      let v=dot(d,w)/det;
      if v<0.||u+v>1.{continue;}
      let t=dot(tri.h.xyz,w)/det;
      if t>0. && t<1. {return true;}
    }
  }
  return false;
}

// Compare identical strip positions in both poses so sample noise cannot
// trigger a reset. Keep the pattern fixed for the replacement estimate.
fn stripTap(k:u32)->vec2f{
  return (vec2f(f32((k*3u)%8u),f32(k))+.5)*.125-.5;
}

fn recordShadow(q:vec2i,p:vec3f,n:vec3f,a:vec4f,b:vec4f,s:f32)->f32{
  let count=u32(swept[0].lo.w);
  // A screen displacement of 0.003 pixels activates the moving resolve.
  if count==0u||a.w==0.||b.z>.00025{return s;}
  let share=stripShare(textureLoad(irradianceMap,q,0).a);
  if share<=0. {return s;}
  let id=u32(textureLoad(positionMap,q,0).w)-1u;
  let origin=p+n*.008;
  let toward=stripCenter(p)-origin;
  let inv=reciprocal(toward);
  for(var i=1u;i<=count;i++){
    let region=swept[i];
    let tag=u32(region.hi.w);
    let caster=tag&127u;
    if caster==id || !boxHit(region,origin,inv,1.){continue;}
    var change=0;
    for(var k=0u;k<8u;k++){
      let uv=stripTap(k);
      let d=toward+vec3f(uv.x*.18,0.,uv.y*.64);
      change+=i32(blockedBy(tag,objects[caster].m,origin,d))-i32(blockedBy(tag,lastObjects[caster].m,origin,d));
    }
    if change==0 {continue;}
    var sum=0.;
    for(var k=0u;k<8u;k++){sum+=stripShadow(p,n,stripTap(k),share);}
    // A negative value also tells the display filter to restart this pixel.
    return -1.-sum*.125;
  }
  return s;
}

// Geometric transfer only. Irradiance is computed at runtime by NePT.
struct V { p:vec4f, n:vec4f, padding:array<vec4f,2> }
struct Bounds { lo:vec4f,hi:vec4f }
@group(0) @binding(0) var<storage,read> verts:array<V>;
@group(0) @binding(1) var<storage,read> boxes:array<Bounds>;
@group(0) @binding(2) var<storage,read> triangles:array<vec4u>;
@group(0) @binding(3) var<storage,read_write> coefficients:array<u32>;
override samples:u32=256u;

fn visibility(origin:vec3f,d:vec3f)->f32{
  let inv=1./select(d,vec3f(1e-8),abs(d)<vec3f(1e-8));
  var nearest=.18;
  var i=0u;
  while i<arrayLength(&boxes){
    let node=boxes[i];
    let a=(node.lo.xyz-origin)*inv;
    let b=(node.hi.xyz-origin)*inv;
    let lo=min(a,b);let hi=max(a,b);
    if max(max(lo.x,lo.y),max(lo.z,0.))>min(min(hi.x,hi.y),min(hi.z,nearest))+.000001{
      i=u32(node.lo.w);continue;
    }
    i++;
    let leaf=u32(node.hi.w);
    let start=leaf>>3u;
    for(var f=start;f<start+(leaf&7u);f++){
      let tri=triangles[f];
      let p=verts[tri.x].p.xyz;
      let u=verts[tri.y].p.xyz-p;
      let v=verts[tri.z].p.xyz-p;
      let h=cross(d,v);let det=dot(u,h);
      if abs(det)<1e-12{continue;}
      let delta=origin-p;
      let x=dot(delta,h)/det;
      if x<0. || x>1.{continue;}
      let w=cross(delta,u);
      let y=dot(d,w)/det;
      if y<0. || x+y>1.{continue;}
      let t=dot(v,w)/det;
      if t>.00009 && t<nearest{
        if t<.012{return 0.;}
        nearest=t;
      }
    }
  }
  return smoothstep(.012,.18,nearest);
}

@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;
  if i>=arrayLength(&verts){return;}
  let vertex=verts[i];
  let n=vertex.n.xyz;
  if dot(n,n)<.5{coefficients[i]=pack4x8unorm(vec4f(.5,.5,.5,1));return;}
  let p=vertex.p.xyz+.00048*n;
  // Continuous orthonormal frame away from the south pole. Each pose
  // shares the same disk coordinates, including duplicate seam vertices.
  let a=1./max(.000001,1.+n.z);
  let u=select(vec3f(1.-n.x*n.x*a,-n.x*n.y*a,-n.x),vec3f(0,-1,0),n.z< -.99999);
  let v=cross(n,u);
  var total=vec4f(0);
  for(var j=0u;j<samples;j++){
    let q=(f32(j)+.5)/f32(samples);
    let angle=f32(j)*2.39996323;
    let d=sqrt(1.-q)*n+sqrt(q)*(u*cos(angle)+v*sin(angle));
    total+=vec4f(d,1.)*visibility(p,d);
  }
  let mean=total/f32(samples);
  // The unobstructed cosine hemisphere has first moment 2n/3.
  // Subtract that component so an isotropic opening has zero residual.
  let bend=mean.xyz-(2./3.)*n*mean.w;
  coefficients[i]=pack4x8unorm(vec4f(.5+1.8*bend,mean.w));
}

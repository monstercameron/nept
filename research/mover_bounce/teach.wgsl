// Offline reference for the ceiling bounce at moving props.
// gpu.mjs appends this file to the renderer's own assembled shader, so ray
// hits, paint, link rounding and lamp profiles come from production code.
// Channel k < 12 is ceiling circuit k. Channel 12 is the practical lamps.
struct Teach {
  count:u32, rays:u32, pass_:u32, seed:u32,
  mode:u32, // 0 plain, 1 nearest, 2 live
  mask:u32, // disabled circuits, read only in live mode
  flags:u32, // 1 direct cap, 2 link cap, 4 constant field,
             // 8 final gather ignores other props, 16 it ignores its own object,
             // 32 no practical lamps
  depth:u32,
  gain:f32, alpha:f32, first:u32, last:u32, // cloth vertex range [first,last)
  eye:vec4f
}
const channels=13u;
struct Query {p:vec4f,n:vec4f} // p.w holds the receiver's own group, or zero
@group(0) @binding(60) var<uniform> T:Teach;
@group(0) @binding(61) var<storage,read_write> D:array<vec4f>;
@group(0) @binding(62) var<storage,read_write> I:array<vec4f>;
@group(0) @binding(63) var<storage,read> total:array<vec4f>;
@group(0) @binding(64) var<storage,read_write> totalOut:array<vec4f>;
@group(0) @binding(65) var<storage,read_write> trimmed:array<Triangle>;
@group(0) @binding(66) var<storage,read_write> tallies:array<vec4f>;
@group(0) @binding(67) var<storage,read> queries:array<Query>;
@group(0) @binding(68) var<storage,read_write> answers:array<vec4f>;

var<private> state:u32;
var<private> acc:array<vec3f,13>;
var<private> notes:array<f32,6>; // rays, misses, back faces, prop hits, capped, close
fn scramble(x:u32)->u32{
  var h=x*747796405u+2891336453u;
  h=((h>>((h>>28u)+4u))^h)*277803737u;
  return (h>>22u)^h;
}
fn startRandom(i:u32){state=scramble(i^scramble(T.pass_^scramble(T.seed)));}
fn draw01()->f32{state=scramble(state+0x9e3779b9u);return f32(state>>8u)*5.9604645e-8;}

fn tube(k:u32)->vec3f{return vec3f(select(-3.1,3.1,(k&1u)!=0u),2.70,stripRows[k>>1u]);}
// How the renderer would light p from circuit k.
//   0: one ray to the tube's center
//   1: average along the tube, stripPower
//   2: one ray to the center, keyPower with its own softening and clamp
// "plain" uses 1 for every circuit, as the handoff proposes. "live" gives the
// nearest active tube the primary role, which depends on the switches.
// "nearest" fixes that role at its all-on assignment, so lamps still add.
fn treatment(p:vec3f,n:vec3f,k:u32)->u32{
  if T.mode==0u{return 1u;}
  let owner=select(circuit(stripCenter(p)),circuit(p),T.mode==1u);
  if owner!=(1u<<k){return 0u;}
  return select(1u,2u,n.y>.18&&p.y<2.);
}
// p already carries the renderer's 5 mm offset along n.
fn ceiling(p:vec3f,n:vec3f,k:u32,xi:f32)->vec3f{
  if T.mode==2u&&(T.mask&(1u<<k))!=0u{return vec3f(0);}
  let source=tube(k);let d=source-p;let d2=dot(d,d);
  // Both tube falloff and the renderer's secondary loop stop at this radius.
  if d2>=110.{return vec3f(0);}
  let how=treatment(p,n,k);
  let white=stripSpectrum(p,source);
  if how==2u{
    let r=sqrt(d2);let l=d/r;
    let y=min(5.,tubeFalloff(d)*keyPower*max(0.,dot(l,n))/(.36+d2));
    if y<=0.||rangeHit(p,l,r-.045,true).ids.x!=0u{return vec3f(0);}
    return white*y;
  }
  if how==0u&&dot(n,d)<=0.{return vec3f(0);}
  let offset=select(0.,(2.*xi-1.)*1.18,how==1u);
  return white*(stripPower*tubeFalloff(d)*lightSample(p,n,d+vec3f(0,0,offset)));
}
fn cosine(n:vec3f,a:f32,phi:f32)->vec3f{
  let axis=select(vec3f(0,1,0),vec3f(0,0,1),abs(n.y)>.95);
  let u=normalize(cross(n,axis));let b=cross(n,u);
  return n*sqrt(max(0.,1.-a))+sqrt(a)*(cos(phi)*u+sin(phi)*b);
}
fn usable(i:u32)->bool{
  let v=mesh[i];let id=u32(v.p.w);
  if id==0u||id>=arrayLength(&objects){return false;}
  return objects[id].tint.w>=.5&&dot(v.n.xyz,v.n.xyz)>=.0001;
}

// Shadowed lamp light at every vertex that secondary rays can reach.
@compute @workgroup_size(64)
fn teachDirect(@builtin(global_invocation_id) tid:vec3u){
  let i=tid.x;if i>=arrayLength(&mesh){return;}
  for(var c=0u;c<channels;c++){D[i*channels+c]=vec4f(0);}
  if !usable(i){return;}
  startRandom(i);
  let v=mesh[i];let m=objects[u32(v.p.w)].m;
  let n=normalize((m*vec4f(v.n.xyz,0.)).xyz);
  let p=(m*vec4f(v.p.xyz,1.)).xyz+.005*n;
  var sum=vec3f(0);
  for(var k=0u;k<12u;k++){
    let taps=select(1u,T.rays,treatment(p,n,k)==1u);
    var y=vec3f(0);let shift=draw01();
    for(var s=0u;s<taps;s++){y+=ceiling(p,n,k,(f32(s)+shift)/f32(taps));}
    y/=f32(taps);sum+=y;D[i*channels+k]=vec4f(y,0.);
  }
  if (T.flags&1u)!=0u{
    // illuminate() clamps the sum of active tubes to 12. For a primary tube
    // sampled along its length, gather() then swaps the clamped estimate for
    // the unclamped running mean. Only the other tubes feel the limit.
    var primary=vec3f(0);var own=12u;
    for(var k=0u;k<12u;k++){if treatment(p,n,k)==1u{own=k;primary=D[i*channels+k].rgb;}}
    let rest=sum-primary;
    let s=max(min(sum,vec3f(12.))-primary,vec3f(0))/max(rest,vec3f(1e-9));
    for(var k=0u;k<12u;k++){if k!=own{D[i*channels+k]=vec4f(D[i*channels+k].rgb*s,0.);}}
  }
  if (T.flags&32u)==0u{D[i*channels+12u]=vec4f(practicalTint*practicalEnergy(p,n),0.);}
}
@compute @workgroup_size(64)
fn teachCombine(@builtin(global_invocation_id) tid:vec3u){
  let i=tid.x*channels;if i>=arrayLength(&D){return;}
  for(var c=0u;c<channels;c++){totalOut[i+c]=vec4f(D[i+c].rgb+I[i+c].rgb,0.);}
}
// One cosine-weighted link, following makeLink() and linkedEnergy().
fn gatherLink(start:vec3f,n:vec3f,a:f32,own:u32){
  let dir=cosine(n,a,6.2831853*draw01());
  var p=start;var hit=rangeHit(p,dir,20.,false);
  if (T.flags&24u)!=0u{
    // Pass through the selected props, up to a bounded number of surfaces.
    for(var k=0u;k<32u&&hit.ids.x!=0u;k++){
      let id=u32(mesh[hit.ids.x].p.w);
      if id<=1u||(T.flags&select(8u,16u,id==own))==0u{break;}
      p+=dir*hit.t;hit=rangeHit(p,dir,20.,false);
    }
  }
  notes[0]+=1.;
  if hit.ids.x==0u{notes[1]+=1.;return;}
  let va=mesh[hit.ids.x];let id=u32(va.p.w);
  let e=mesh[hit.ids.y].p.xyz-va.p.xyz;let g=mesh[hit.ids.z].p.xyz-va.p.xyz;
  notes[2]+=f32(dot((objects[id].m*vec4f(cross(e,g),0.)).xyz,dir)>0.);
  notes[3]+=f32(id>1u);notes[5]+=f32(hit.t<.02);
  let link=makeLink(hit,draw01());
  if link.x==0u{return;}
  if (T.flags&4u)!=0u{acc[0]+=vec3f(1);return;}
  let rho=unpack4x8unorm(link.y).rgb;
  var scale=rho;
  if (T.flags&2u)!=0u{
    var y=vec3f(0);
    for(var c=0u;c<channels;c++){y+=total[link.x*channels+c].rgb;}
    // Share the clamped energy in proportion, so the channels still sum to it.
    scale=min(rho*y,vec3f(2.))/max(y,vec3f(1e-9));
    notes[4]+=f32(any(rho*y>vec3f(2.)));
  }
  for(var c=0u;c<channels;c++){acc[c]+=scale*total[link.x*channels+c].rgb;}
}
@compute @workgroup_size(64)
fn teachSolve(@builtin(global_invocation_id) tid:vec3u){
  let i=tid.x;if i>=arrayLength(&mesh){return;}
  if usable(i){
    startRandom(i);
    let v=mesh[i];let m=objects[u32(v.p.w)].m;
    let n=normalize((m*vec4f(v.n.xyz,0.)).xyz);
    let p=(m*vec4f(v.p.xyz,1.)).xyz+.005*n;
    for(var s=0u;s<T.rays;s++){gatherLink(p,n,(f32(s)+draw01())/f32(T.rays),0u);}
  }
  for(var c=0u;c<channels;c++){
    let j=i*channels+c;
    I[j]=vec4f(mix(I[j].rgb,T.gain*acc[c]/f32(T.rays),T.alpha),0.);
  }
}
fn store(q:u32){
  let base=(q*2u+(T.pass_&1u))*channels;
  for(var c=0u;c<channels;c++){
    var w=0.;if c<6u{w=notes[c];}
    answers[base+c]+=vec4f(T.gain*acc[c],w);
  }
}
// Final gather from the solved vertex field at any position and normal.
@compute @workgroup_size(64)
fn teachQuery(@builtin(global_invocation_id) tid:vec3u){
  let q=tid.x;if q>=T.count{return;}
  startRandom(q);
  let n=normalize(queries[q].n.xyz);let p=queries[q].p.xyz+.005*n;
  for(var s=0u;s<T.rays;s++){gatherLink(p,n,(f32(s)+draw01())/f32(T.rays),u32(queries[q].p.w));}
  store(q);
}
// Independent check. Light the actual hit points along each path instead of
// interpolating a vertex solution. Caps are not applied.
@compute @workgroup_size(64)
fn teachTrace(@builtin(global_invocation_id) tid:vec3u){
  let q=tid.x;if q>=T.count{return;}
  startRandom(q);
  for(var s=0u;s<T.rays;s++){
    var n=normalize(queries[q].n.xyz);var p=queries[q].p.xyz+.005*n;
    var through=vec3f(1);notes[0]+=1.;
    for(var b=0u;b<T.depth;b++){
      let a=select(draw01(),(f32(s)+draw01())/f32(T.rays),b==0u);
      let hit=rangeHit(p,cosine(n,a,6.2831853*draw01()),20.,false);
      if hit.ids.x==0u{break;}
      let link=makeLink(hit,0.);
      if link.x==0u{break;}
      let va=mesh[hit.ids.x];let vb=mesh[hit.ids.y];let vc=mesh[hit.ids.z];
      let w=hit.bary;let m=objects[u32(va.p.w)].m;
      n=(m*vec4f(va.n.xyz*w.x+vb.n.xyz*w.y+vc.n.xyz*w.z,0.)).xyz;
      if dot(n,n)<.0001{break;}
      n=normalize(n);
      p=(m*vec4f(va.p.xyz*w.x+vb.p.xyz*w.y+vc.p.xyz*w.z,1.)).xyz+.005*n;
      // store() applies the gain of the first bounce.
      through*=unpack4x8unorm(link.y).rgb*select(T.gain,1.,b==0u);
      for(var k=0u;k<12u;k++){acc[k]+=through*ceiling(p,n,k,draw01());}
      acc[12]+=through*practicalTint*practicalEnergy(p,n);
    }
  }
  store(q);
}
// Collapse the fabric's triangles. A zero determinant is skipped by rangeHit.
@compute @workgroup_size(64)
fn teachTrim(@builtin(global_invocation_id) tid:vec3u){
  let i=tid.x;if i>=arrayLength(&faces){return;}
  var t=faces[i];let v=u32(t.p.w);
  if v>=T.first&&v<T.last{t.e=vec4f(0,0,0,t.e.w);t.h=vec4f(0,0,0,t.h.w);}
  trimmed[i]=t;
}
// Sum the probe written by the live estimate pass, in two halves of time.
@compute @workgroup_size(64)
fn teachTally(@builtin(global_invocation_id) tid:vec3u){
  let i=tid.x;let n=arrayLength(&bounce);if i>=n{return;}
  tallies[T.pass_*n+i]+=bounce[i];
}
// Raw probe values, then the same after the one-ring filter in estimate().
@compute @workgroup_size(64)
fn teachFilter(@builtin(global_invocation_id) tid:vec3u){
  let i=tid.x;let n=arrayLength(&bounce);if i>=n{return;}
  let v=mesh[i];let near=adjacent[i];
  var sum=2.*bounce[i].rgb;var mass=2.;
  for(var j=0u;j<4u;j++){
    let u=mesh[near[j]];
    let w=max(0.,dot(v.n.xyz,u.n.xyz))/(1.+distance(u.p.xyz,v.p.xyz)*2.);
    sum+=w*bounce[near[j]].rgb;mass+=w;
  }
  tallies[i]=bounce[i];tallies[n+i]=vec4f(sum/mass,1.);
}
// One when a receiver faces the eye with nothing in between.
@compute @workgroup_size(64)
fn teachSee(@builtin(global_invocation_id) tid:vec3u){
  let q=tid.x;if q>=T.count{return;}
  let n=normalize(queries[q].n.xyz);let p=queries[q].p.xyz+.005*n;
  let d=T.eye.xyz-p;let r=length(d);
  answers[q]=vec4f(f32(dot(n,d)>0.&&rangeHit(p,d/r,r-.01,true).ids.x==0u));
}

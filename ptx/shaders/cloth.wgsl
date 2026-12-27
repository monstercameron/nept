// The cloth solver with one block per panel. The captured version dispatches
// 24 passes per substep, and each switch drains the GPU. Panels never touch
// one another, so everything except the two network passes runs behind
// in-block barriers here. Appended to the captured module.
struct Packed { p:vec4f,n:vec4f,extra:vec4u }
struct Triangle { p:vec4f,e:vec4f,f:vec4f }
@group(9) @binding(0) var<storage,read> jobs:array<u32>;
@group(9) @binding(1) var<storage,read_write> vertices:array<Packed>;
@group(9) @binding(2) var<storage,read_write> faces:array<Triangle>;
const first=97264u;
const panelSize=384u;
var<workgroup> pn_peak:array<f32,384>;
var<workgroup> pn_free:array<f32,384>;
var<workgroup> pn_sumsq:array<f32,384>;
var<workgroup> pn_pos:array<vec4f,384>;

// Peak, free count and scaled square sum of each run of 64 vertices.
fn reduceGradient(i:u32,lane:u32){
  let raw=state_vec[slot_raw_grad(i)].xyz;
  let own=lane&63u;let base=lane&448u;
  let a=abs(raw);
  pn_peak[lane]=max(a.x,max(a.y,a.z));
  pn_free[lane]=select(1.,0.,is_pinned(i));
  workgroupBarrier();
  for(var s=32u;s>0u;s=s>>1u){
    if own<s{pn_peak[lane]=max(pn_peak[lane],pn_peak[lane+s]);pn_free[lane]+=pn_free[lane+s];}
    workgroupBarrier();
  }
  let peak=pn_peak[base];
  let sc=raw*select(1.,1./peak,peak>0.);
  pn_sumsq[lane]=dot(sc,sc);
  workgroupBarrier();
  for(var s=32u;s>0u;s=s>>1u){
    if own<s{pn_sumsq[lane]+=pn_sumsq[lane+s];}
    workgroupBarrier();
  }
  if own==0u{
    let slot=8u+(i/64u)*3u;
    aux_f32[slot]=peak;aux_f32[slot+1u]=pn_sumsq[lane];aux_f32[slot+2u]=pn_free[lane];
  }
}
@compute @workgroup_size(384) fn panelPredict(@builtin(global_invocation_id) gid:vec3u,@builtin(local_invocation_index) lane:u32){
  predictVertex(gid.x);
  workgroupBarrier();
  gradientVertex(gid.x);
  reduceGradient(gid.x,lane);
}
@compute @workgroup_size(384) fn panelApply(@builtin(global_invocation_id) gid:vec3u,@builtin(local_invocation_index) lane:u32){
  let first_=gid.x<panelSize;
  stepScale(lane,first_);
  applyVertex(gid.x);
  workgroupBarrier();
  gradientVertex(gid.x);
  reduceGradient(gid.x,lane);
}
fn pull(j:u32,p:vec3f,rest:f32)->vec3f{
  let d=pn_pos[j].xyz-p;
  let len=max(1e-6,length(d));
  let excess=len-clamp(len,rest*.992,rest*1.008);
  return d*(excess/len);
}
@compute @workgroup_size(384) fn panelFinish(@builtin(global_invocation_id) gid:vec3u,@builtin(local_invocation_index) lane:u32){
  let i=gid.x;
  stepScale(lane,i<panelSize);
  applyVertex(i);
  // Red-black stretch limiter in shared memory, rest lengths in registers.
  let pinned=is_pinned(i);
  let own=state_vec[slot_pin(i)].xyz;
  let row=lane/16u;let col=lane&15u;
  let up=select(lane-16u,lane,row==0u);let down=select(lane+16u,lane,row==23u);
  let left=select(lane-1u,lane,col==0u);let right=select(lane+1u,lane,col==15u);
  let base=i-lane;
  let rest=vec4f(distance(own,state_vec[slot_pin(base+up)].xyz),distance(own,state_vec[slot_pin(base+down)].xyz),
    distance(own,state_vec[slot_pin(base+left)].xyz),distance(own,state_vec[slot_pin(base+right)].xyz));
  var p=state_vec[slot_cand(i)].xyz;
  pn_pos[lane]=vec4f(p,0.);
  workgroupBarrier();
  let color=(row+col)&1u;
  for(var round=0u;round<10u;round++){
    if (round&1u)==color && !pinned{
      p+=.44*(pull(up,p,rest.x)+pull(down,p,rest.y)+pull(left,p,rest.z)+pull(right,p,rest.w));
      pn_pos[lane]=vec4f(p,0.);
    }
    workgroupBarrier();
  }
  state_vec[slot_cand(i)]=vec4f(p,0.);
  workgroupBarrier();
  advanceVertex(i);
}
// Normals of the interpolated pose, then the copies used by rendering and by
// the transport solver. Everything here only reads the finished substep.
@compute @workgroup_size(384) fn panelPublish(@builtin(global_invocation_id) gid:vec3u){
  let i=gid.x;
  normalVertex(i);
  if i<params.counts.x{
    let v=render_verts[i];
    let j=first+i;
    vertices[j].p=vec4f(v.pos.xyz,vertices[j].p.w);
    vertices[j].n=vec4f(v.normal.xyz,vertices[j].n.w);
  }
  for(var k=i;k<arrayLength(&jobs);k+=2688u){
    let j=jobs[k];
    let t=faces[j];
    let a=interpolated(u32(t.p.w)-first);
    let b=interpolated(u32(t.e.w)-first);
    let c=interpolated(u32(t.f.w)-first);
    faces[j]=Triangle(vec4f(a,t.p.w),vec4f(b-a,t.e.w),vec4f(c-a,t.f.w));
  }
}
// The scale head runs on 96 lanes of every panel, then all lanes read it.
fn stepScale(c:u32,commit:bool){
  if c<96u{sa_pool[c]=f32(atomicLoad(&pool_i32[c]))*INV_POOL_SCALE/f32(params.counts.x);}
  workgroupBarrier();
  if c<96u{
    var y=bitcast<f32>(weights[OFF_BS1+c]);
    for(var k2=0u;k2<48u;k2+=4u){
      let at=OFF_S1+k2*96u+c;
      let w0=unpack2x16float(weights[at]);let w1=unpack2x16float(weights[at+96u]);
      let w2=unpack2x16float(weights[at+192u]);let w3=unpack2x16float(weights[at+288u]);
      let k=k2*2u;
      y=fma(sa_pool[k],w0.x,fma(sa_pool[k+1u],w0.y,y));
      y=fma(sa_pool[k+2u],w1.x,fma(sa_pool[k+3u],w1.y,y));
      y=fma(sa_pool[k+4u],w2.x,fma(sa_pool[k+5u],w2.y,y));
      y=fma(sa_pool[k+6u],w3.x,fma(sa_pool[k+7u],w3.y,y));
    }
    let a=silu(y);
    sa_s0[c]=a*bitcast<f32>(weights[OFF_S2+c]);
    sa_s1[c]=a*bitcast<f32>(weights[OFF_S2+96u+c]);
    sa_s2[c]=a*bitcast<f32>(weights[OFF_S2+192u+c]);
  }
  workgroupBarrier();
  if c<32u{
    sa_s0[c]+=sa_s0[c+32u]+sa_s0[c+64u];
    sa_s1[c]+=sa_s1[c+32u]+sa_s1[c+64u];
    sa_s2[c]+=sa_s2[c+32u]+sa_s2[c+64u];
  }
  workgroupBarrier();
  for(var s=16u;s>0u;s=s>>1u){
    if c<s{sa_s0[c]+=sa_s0[c+s];sa_s1[c]+=sa_s1[c+s];sa_s2[c]+=sa_s2[c+s];}
    workgroupBarrier();
  }
  if c==0u{
    let z=vec3f(sa_s0[0],sa_s1[0],sa_s2[0])+
      vec3f(bitcast<f32>(weights[OFF_BS2]),bitcast<f32>(weights[OFF_BS2+1u]),bitcast<f32>(weights[OFF_BS2+2u]));
    let ctrl=2.*tanh(clamp(z*.5,vec3f(-15.),vec3f(15.)))-vec3f(1.);
    let next=clamp(vec3f(aux_f32[0],aux_f32[1],aux_f32[2])+ctrl,vec3f(params.wind1.w),vec3f(params.wind1.z));
    sa_step_scale=exp(next);
    if commit{aux_f32[3]=next.x;aux_f32[4]=next.y;aux_f32[5]=next.z;}
  }
  workgroupBarrier();
}
// Inverse RMS of the free gradient from the 42 partial sums. Every encoder
// tile repeats this short loop, which is cheaper than one more launch.
fn gradientScale()->f32{
  let count=params.counts.w;
  var peak=0.;var free=0.;
  for(var p=0u;p<count;p++){peak=max(peak,aux_f32[8u+p*3u]);free+=aux_f32[10u+p*3u];}
  let inv=select(1.,1./peak,peak>0.);
  var sum=0.;
  for(var p=0u;p<count;p++){let r=aux_f32[8u+p*3u]*inv;sum+=aux_f32[9u+p*3u]*r*r;}
  return 1./max(peak*sqrt(max(sum/max(3.*free,1.),TINY)),TINY);
}

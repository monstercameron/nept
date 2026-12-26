struct Frame {
  vp:mat4x4f, lastVP:mat4x4f,
  eye:vec4f, lamp:vec4f, motion:vec4f, prior:vec4f, focus:vec4f,
  info:vec4u, // mode, vertex count, first moving node, node count
  flags:vec4u, // iteration, reflection pattern, scene, layer
  viewport:vec4f,
  jitter:vec4f
}
struct Vertex {p:vec4f,n:vec4f,c:vec4f,extra:vec4f}
struct Node {lo:vec4f,hi:vec4f}
struct State {base:vec4f,slope:vec4f}
struct Hit { t:f32, tri:u32, bary:vec3f }
@group(0) @binding(0) var<uniform> f:Frame;
@group(0) @binding(1) var<storage,read> verts:array<Vertex>;
@group(0) @binding(2) var<storage,read> tris:array<vec4u>;
@group(0) @binding(3) var<storage,read> tree:array<Node>;
@group(0) @binding(4) var<storage,read_write> states:array<State>;
@group(0) @binding(5) var<storage,read_write> gi:array<vec4f>;
@group(0) @binding(6) var<storage,read> light:array<vec4f>;
@group(0) @binding(7) var posTex:texture_2d<f32>;
@group(0) @binding(8) var normTex:texture_2d<f32>;
@group(0) @binding(9) var litTex:texture_2d<f32>;
@group(0) @binding(10) var baseTex:texture_2d<f32>;
@group(0) @binding(11) var rayTex:texture_2d<f32>;
@group(0) @binding(12) var history:texture_2d<f32>;
@group(0) @binding(13) var oldPos:texture_2d<f32>;
@group(0) @binding(14) var resultTex:texture_2d<f32>;
@group(0) @binding(15) var atlas:texture_2d_array<f32>;
@group(0) @binding(16) var filtering:sampler;
fn surfaceColor(uv:vec2f,material:f32)->vec3f{
  return textureSampleLevel(atlas,filtering,uv,i32(round(material))-1,0.).rgb;
}

const PI=3.14159265;
fn hash(x:u32)->u32 {
  var h=x*747796405u+2891336453u;
  h=((h>>((h>>28u)+4u))^h)*277803737u;
  return (h>>22u)^h;
}
fn rnd(x:u32)->f32{return f32(hash(x))*2.32830644e-10;}
fn hemi(n:vec3f,a:f32,b:f32)->vec3f{
  let axis=select(vec3f(0,1,0),vec3f(0,0,1),abs(n.y)>.96);
  let u=normalize(cross(n,axis));let v=cross(n,u);
  return n*sqrt(max(0.,1.-a))+sqrt(a)*(cos(b*6.2831853)*u+sin(b*6.2831853)*v);
}
fn intersectScene(origin:vec3f,d:vec3f,limit:f32,shadow:bool)->Hit{
  let inv=1./select(d,vec3f(1e-8),abs(d)<vec3f(1e-8));
  var h=Hit(limit,0xffffffffu,vec3f(0));
  var o=origin; var i=0u;
  while i<f.info.w {
    if i==f.info.z {o=origin-f.motion.xyz;}
    let node=tree[i];
    let a=(node.lo.xyz-o)*inv;let b=(node.hi.xyz-o)*inv;
    let l=min(a,b);let r=max(a,b);
    let first=max(max(l.x,l.y),max(l.z,0.));
    let last=min(min(r.x,r.y),min(r.z,h.t));
    if first>last+0.00001 {i=u32(node.lo.w);continue;}
    i++;
    let packed=u32(node.hi.w);
    let start=packed>>3u;
    for(var j=start;j<start+(packed&7u);j++){
      let ids=tris[j];
      let p=verts[ids.x].p.xyz;
      let e1=verts[ids.y].p.xyz-p;let e2=verts[ids.z].p.xyz-p;
      let tvec=o-p;let pv=cross(d,e2);let det=dot(e1,pv);
      if abs(det)<1.e-9 {continue;}
      let u=dot(tvec,pv)/det;
      if u<0.||u>1. {continue;}
      let q=cross(tvec,e1);let v=dot(d,q)/det;
      if v<0.||v+u>1. {continue;}
      let t=dot(e2,q)/det;
      if t>.001 && t<h.t {
        h=Hit(t,j,vec3f(1.-u-v,u,v));
        if shadow {return h;}
      }
    }
  }
  return h;
}
fn valueNoise(p:vec2f)->f32{
  let cell=vec2u(floor(p+vec2f(2048.)));
  let k=cell.x+cell.y*131071u;
  let a=fract(p);let t=a*a*(3.-2.*a);
  return mix(mix(rnd(k),rnd(k+1),t.x),mix(rnd(k+131071),rnd(k+131072),t.x),t.y);
}
fn clouds(uv:vec2f)->f32{
  var p=uv;var v=0.;var w=.52;
  for(var i=0;i<7;i++){
    v+=valueNoise(p)*w;
    p=mat2x2f(1.61,-1.23,1.23,1.61)*p+vec2f(13.,7.);
    w*=.5;
  }
  return v;
}
fn sky(d:vec3f)->vec3f{
  if f.flags.z==1u {
    let center=normalize(vec3f(-.058,.125,-1.));
    let r=distance(d,center)/.221;
    let star=rnd(u32((d.x+1.)*950.)+2048*u32((d.y+1.)*950.));
    let rim=vec3f(.054,.37,.89)*exp(-abs(r-1.)*42.)*clamp(.67+3.*d.x+2.*d.y,.04,1.);
    if r<1. {
      let n=normalize((d-center)/.221-center*sqrt(max(0.,1.-r*r)));
      let sun=smoothstep(-.12,.85,dot(n,normalize(vec3f(.9,.65,.09))));
      let uv=n.xy/(n.z+.95)*9.;
      let terrain=clouds(uv);
      let cloud=clouds(uv*2.8+terrain*3.);
      let land=mix(vec3f(.009,.06,.24),vec3f(.13,.24,.16),smoothstep(.5,.57,terrain));
      return rim+vec3f(.002,.005,.016)+sun*(mix(land,vec3f(.86,.94,1.),smoothstep(.46,.7,cloud))+
        vec3f(.05,.32,.73)*pow(r,5.));
    }
    return vec3f(.004,.008,.025)+rim+select(0.,.22+star,star>.9988);
  }
  if f.flags.z==3u||f.flags.z==4u {
    return mix(vec3f(.47,.6,.82),vec3f(1.85,2.02,2.26),clamp(.95-d.y,0.,1.));
  }
  let t=clamp(.48+.58*d.y,0.,1.);
  return mix(vec3f(.016,.024,.038),vec3f(.48,.54,.65),t*t)+
    select(vec3f(0.),vec3f(1.7),abs(d.x)>.72&&d.y>.04&&d.y<.75);
}
fn radiance(h:Hit,d:vec3f)->vec3f{
  if h.tri==0xffffffffu {return sky(d);}
  let idx=tris[h.tri];
  return light[idx.x].rgb*h.bary.x+light[idx.y].rgb*h.bary.y+light[idx.z].rgb*h.bary.z;
}
fn direct(p:vec3f,n:vec3f,seed:u32)->vec3f{
  let ray=f.lamp.xyz-p+vec3f(rnd(seed)-.5,0,rnd(seed+7)-.5)*f.lamp.w*2.;
  let r=length(ray);let l=ray/r;
  let strength=max(0.,dot(n,l))*f.motion.w/(1.+r*r);
  if strength<.0001 {return vec3f(0);}
  let vis=intersectScene(p+n*.004,l,r-.01,true);
  return select(vec3f(0),vec3f(1.,.915,.79)*strength,vis.tri==0xffffffffu);
}
fn bounceAt(h:Hit,d:vec3f)->vec3f{
  if h.tri==0xffffffffu {return sky(d);}
  if f.flags.x==0u {return vec3f(0);}
  let idx=tris[h.tri];
  if verts[idx.x].extra.x>0. {return vec3f(0);}
  return min(vec3f(4.),gi[idx.x].rgb*h.bary.x+gi[idx.y].rgb*h.bary.y+gi[idx.z].rgb*h.bary.z);
}

// Surface samples are mesh vertices. Only the current phase traces new rays.
// No read/write race: gather reads last frame's gi and writes only observations.
@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) gid:vec3u){
  let i=gid.x+gid.y*65536u;
  if i>=f.info.y {return;}
  let frame=f.flags.x;
  let full=frame<4u || f.info.x==2u;
  if !full && i%10u!=frame%10u {return;}
  let v=verts[i];
  let p=v.p.xyz+f.motion.xyz*v.p.w;
  let n=v.n.xyz;
  let seed=hash(i+frame*57913u);
  var flux=vec3f(0.);
  let samples=select(5u,2u,f.info.y>80000u);
  for(var j=0u;j<samples;j++){
    let k=seed+j*3331u;
    let dir=hemi(n,rnd(k+91),rnd(k+13));
    let hit=intersectScene(p+n*.004,dir,40.,false);
    flux+=direct(p,n,k)+bounceAt(hit,dir)*.69;
  }
  let ambient=select(vec3f(.047,.055,.067),vec3f(.115,.136,.168),f.flags.z==3u);
  let sampleLight=flux/f32(samples)+ambient;
  let old=states[i].base;
  let interval=max(1.,f32(frame)-old.w);
  let alpha=select(select(.18,.40,v.p.w>0.),1.,frame==0u);
  let value=mix(old.xyz,sampleLight,alpha);
  states[i].slope=vec4f(select((value-old.xyz)/interval,vec3f(0),frame==0u),0);
  states[i].base=vec4f(value,f32(frame));
}
@compute @workgroup_size(64)
fn estimate(@builtin(global_invocation_id) gid:vec3u){
  let i=gid.x+gid.y*65536u;
  if i>=f.info.y {return;}
  let v=verts[i];let obs=states[i];
  let age=f32(f.flags.x)-obs.base.w;
  var y=obs.base.xyz;
  if age>0. && f.info.x!=3u {
    var avg=vec3f(0);var spread=vec3f(0);
    var local:array<vec3f,4>;
    for(var j=0u;j<4u;j++){
      let k=(i/40u)*40u+j*10u+f.flags.x%10u;
      let a=min(k,f.info.y-1);
      let valid=k<f.info.y && verts[a].extra.y==v.extra.y && dot(v.n.xyz,verts[a].n.xyz)>.65 &&
        distance(v.p.xyz,verts[a].p.xyz)<1.35;
      local[j]=select(obs.slope.xyz,states[a].slope.xyz,valid);
      avg+=local[j]*.25;
    }
    for(var j=0u;j<4u;j++){spread+=abs(local[j]-avg)*.25;}
    let proximity=clamp(5.*(length(v.p.xyz-f.focus.xyz-f.motion.xyz)-.55),0.,6.);
    for(var c=0u;c<3u;c++){
      let own=obs.slope[c];let s=100./(.1+y[c]);
      var coeff=vec2f(.5,.25);
      if f.info.x==0u {
        coeff=patchNet(min(vec4f(6),vec4f(abs(own),abs(avg[c]),spread[c],abs(own-avg[c]))*s),
          vec4f(min(6.,y[c]),v.c[c],proximity,age*.1),vec4f(0));
      }
      let delta=age*dot(coeff,vec2f(own,avg[c]));
      y[c]+=clamp(delta,-.15*y[c],.15*y[c]);
    }
  }
  gi[i]=vec4f(v.c.rgb*(max(y,vec3f(0))*(1.-.83*v.c.w)+v.extra.x),1);
}

struct Raster {
  @builtin(position) screen:vec4f,
  @location(0) p:vec4f, @location(1) n:vec4f,
  @location(2) lit:vec4f, @location(3) c:vec4f, @location(4) uv:vec2f
}
@vertex fn primary(@builtin(vertex_index) id:u32)->Raster {
  let index=tris[id/3u][id%3u];
  let v=verts[index];let p=v.p.xyz+v.p.w*f.motion.xyz;
  var clip=f.vp*vec4f(p,1.);
  clip=vec4f(clip.xy+f.jitter.xy*vec2f(2.,-2.)*clip.w/f.viewport.xy,clip.zw);
  clip.z=(clip.z+clip.w)*.5;
  var lit=light[index].rgb;
  if f.flags.z==3u {lit/=max(vec3f(.0001),v.c.rgb);}
  return Raster(clip,vec4f(p,v.extra.y+v.p.w*1024.),v.n,vec4f(lit,v.c.a),vec4f(v.c.rgb,v.extra.x),v.extra.zw);
}
struct Gbuffer {
  @location(0) p:vec4f,@location(1) n:vec4f,
  @location(2) lit:vec4f,@location(3) c:vec4f
}
@fragment fn geometry(v:Raster)->Gbuffer{
  let n=normalize(v.n.xyz);
  var g=Gbuffer(v.p,vec4f(select(n,-n,dot(n,v.p.xyz-f.eye.xyz)>0.),v.n.w),v.lit,v.c);
  if f.flags.z==3u {
    let color=surfaceColor(v.uv,v.p.w);
    g.lit=vec4f(v.lit.rgb*color,v.lit.a);
    g.c=vec4f(color,v.c.a);
  }
  return g;
}
@vertex fn screen(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{
  return vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,0.,1.);
}
fn viewDirection(pixel:vec2f)->vec3f{
  let uv=vec2f(pixel.x/f.viewport.x,1.-pixel.y/f.viewport.y)*2.-1.;
  let a=vec3f(f.vp[0].x,f.vp[1].x,f.vp[2].x);
  let b=vec3f(f.vp[0].y,f.vp[1].y,f.vp[2].y);
  let c=vec3f(f.vp[0].w,f.vp[1].w,f.vp[2].w);
  return normalize(c+a*uv.x/dot(a,a)+b*uv.y/dot(b,b));
}

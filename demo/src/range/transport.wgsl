struct RayVertex {p:vec4f,n:vec4f,uv:vec2f,skin:vec2u}
struct BoxNode {lo:vec4f,hi:vec4f}
struct SurfaceHit {t:f32, ids:vec3u, bary:vec3f}
// Powers packs two half floats into the former validity lane. Zero is
// reserved for an invalid observation. The upper half holds lamp energy.
// In the lower half, values >= 1 carry the screen shadow key plus one.
// Other vertices store the primary fixture and sample count below one,
// giving them zero screen shadow share. Integer multiples of 1/2048 up
// to one round-trip through binary16 exactly.
struct Observation {
  irradiance:vec4f, // RGB and the frame sampled
  slope:vec3f, powers:u32,
  pose:vec4f, // World position and number of sampled ray pairs
  direct:vec4f // Shadowed strip lighting and running primary sample power
}
const practicalTint=vec3f(1.,.385,.105);
fn lighting(obs:Observation)->vec3f{
  return obs.irradiance.rgb+practicalTint*unpack2x16float(obs.powers).y;
}
fn lampChanged(p:vec3f)->bool{
  // The reach is sqrt(10) metres plus the offset from fixture to source.
  if f.reactive.y==0.{return false;}
  let v=max(f.changedLo.xyz-p,p-f.changedHi.xyz);
  return f.changedLo.w==0.||all(v<=vec3f(3.55));
}
@group(0) @binding(13) var<storage,read> mesh:array<RayVertex>;
struct Triangle {p:vec4f,e:vec4f,h:vec4f}
@group(0) @binding(14) var<storage,read> faces:array<Triangle>;
@group(0) @binding(15) var<storage,read> nodes:array<BoxNode>;
@group(0) @binding(16) var<storage,read> bounds:array<BoxNode>;
@group(0) @binding(17) var<storage,read_write> observations:array<Observation>;
@group(0) @binding(18) var<storage,read_write> bounce:array<vec4f>;
@group(0) @binding(19) var<storage,read> adjacent:array<vec4u>;
@group(0) @binding(20) var<storage,read> resolved:array<vec4f>;

// Cache visibility separately from light. Each link is an unbiased draw
// from the barycentric weights, plus the material at the actual ray hit.
// Two packed links per aligned word, updated in batches of two.
const linkPairs=12u;
@group(0) @binding(46) var<storage,read_write> newLinks:array<vec4u>;
@group(0) @binding(47) var<storage,read> links:array<vec4u>;
@group(0) @binding(48) var<storage,read_write> newIndirect:array<vec4f>;
@group(0) @binding(49) var<storage,read> incoming:array<vec4f>;
@group(0) @binding(50) var<storage,read> previousIndirect:array<vec4f>;
@group(0) @binding(51) var<storage,read_write> historyOut:array<vec4f>;
fn makeLink(hit:SurfaceHit,xi:f32)->vec2u{
  if hit.ids.x==0u{return vec2u(0);}
  let a=mesh[hit.ids.x];let b=mesh[hit.ids.y];let c=mesh[hit.ids.z];
  let w=hit.bary;
  let uv=a.uv*w.x+b.uv*w.y+c.uv*w.z;
  let rho=paintAt(uv,1.);
  if any(emission(uv,rho,a.p.xyz)>vec3f(0)){return vec2u(0);}
  let id=select(select(hit.ids.z,hit.ids.y,xi<w.x+w.y),hit.ids.x,xi<w.x);
  let color=mix(vec3f(lum(rho)),rho,f.transportMode.y);
  return vec2u(id,pack4x8unorm(vec4f(color,0.)));
}
fn random01(x:u32)->f32{
  var h=x*747796405u+2891336453u;
  h=((h>>((h>>28u)+4u))^h)*277803737u;
  return f32((h>>22u)^h)*2.32830644e-10;
}
fn reciprocal(d:vec3f)->vec3f{return 1./select(d,vec3f(1e-8),abs(d)<vec3f(1e-8));}
fn boxHit(node:BoxNode,origin:vec3f,rd:vec3f,limit:f32)->bool{
  let a=(node.lo.xyz-origin)*rd;let b=(node.hi.xyz-origin)*rd;
  let l=min(a,b);let r=max(a,b);
  return max(max(l.x,l.y),max(l.z,0.))<=min(min(r.x,r.y),min(r.z,limit))+.00001;
}
fn rangeHit(origin:vec3f,dir:vec3f,limit:f32,anyHit:bool)->SurfaceHit{
  var hit=SurfaceHit(limit,vec3u(0),vec3f(0));
  let inv=reciprocal(dir);
  var i=0u;
  while i<arrayLength(&bounds){
    let node=bounds[i];
    if !boxHit(node,origin,inv,hit.t){i=u32(node.lo.w);continue;}
    i++;
    let tag=u32(node.hi.w);
    if tag==0u{continue;}
    let obj=objects[tag&127u];
    if obj.tint.w<.5 {continue;}
    let inverseRotation=transpose(mat3x3f(obj.m[0].xyz,obj.m[1].xyz,obj.m[2].xyz));
    let o=inverseRotation*(origin-obj.m[3].xyz);
    let d=inverseRotation*dir;let rd=reciprocal(d);
    var j=tag>>7u;
    let end=u32(nodes[j].lo.w);
    while j<end{
      let box=nodes[j];
      if !boxHit(box,o,rd,hit.t){j=u32(box.lo.w);continue;}
      j++;
      let leaf=u32(box.hi.w);let first=leaf>>3u;
      for(var a=first;a<first+(leaf&7u);a++){
        let tri=faces[a];
        let p=tri.p.xyz;let e=tri.e.xyz;let h=tri.h.xyz;
        let crossD=cross(d,h);let det=dot(e,crossD);
        if abs(det)<1e-9{continue;}
        let delta=o-p;let u=dot(delta,crossD)/det;
        if u<0. || u>1.{continue;}
        let w=cross(delta,e);let v=dot(d,w)/det;
        if v<0. || v+u>1.{continue;}
        let t=dot(h,w)/det;
        if t>.001 && t<hit.t{
          let ids=vec3u(u32(tri.p.w),u32(tri.e.w),u32(tri.h.w));
          hit=SurfaceHit(t,ids,vec3f(1.-u-v,u,v));if anyHit{return hit;}
        }
      }
    }
  }
  return hit;
}

// Glossy rays can read the fully solved field after the estimate pass.
fn rayColor(hit:SurfaceHit)->vec3f{
  if hit.ids.x==0u{return vec3f(0);}
  let a=mesh[hit.ids.x];let b=mesh[hit.ids.y];let c=mesh[hit.ids.z];let w=hit.bary;
  let uv=a.uv*w.x+b.uv*w.y+c.uv*w.z;
  let rho=paintAt(uv,1.);
  // Start indirect paths with a neutral prior until a solved frame exists.
  var y=vec3f(0);
  if f.gi.x>0u{
    y=resolved[hit.ids.x].rgb*w.x+resolved[hit.ids.y].rgb*w.y+resolved[hit.ids.z].rgb*w.z;
  }
  let emitted=emission(uv,rho,a.p.xyz);
  if any(emitted>vec3f(0)){return emitted;}
  if f.beamOrigin.w>0. {
    let m=objects[u32(a.p.w)].m;
    let p=(m*vec4f(a.p.xyz*w.x+b.p.xyz*w.y+c.p.xyz*w.z,1.)).xyz;
    let n=(m*vec4f(a.n.xyz*w.x+b.n.xyz*w.y+c.n.xyz*w.z,0.)).xyz;
    y+=beamEnergy(p,n);
  }
  return rho*y;
}
fn lightSample(p:vec3f,n:vec3f,delta:vec3f)->f32{
  let d2=dot(delta,delta);
  let l=delta*inverseSqrt(d2+.000001);
  let nl=dot(n,l);
  if nl<=0. {return 0.;}
  let h=rangeHit(p,l,sqrt(d2)-.045,true);
  return select(0.,nl/(.24+d2),h.ids.x==0u);
}
// Only the modeled lamps emit warm local light. Movable fixtures use their
// current rigid transform, the wall sconces use the exported bulb positions.
// xyz is the first directional moment for airborne objects. Surface
// transport needs only the original scalar power in w.
fn practicalAt(p:vec3f,n:vec3f,inAir:bool)->vec4f{
  let lamps=array<vec3f,7>(
    (objects[4].m*vec4f(-2.42,-.09,4.81,1.)).xyz,
    (objects[18].m*vec4f(2.42,-.69,4.61,1.)).xyz,
    (objects[28].m*vec4f(-.19,-.53,8.91,1.)).xyz,
    vec3f(6.,1.48,10.54),vec3f(sign(p.x)*4.39,1.34,5.91),
    (objects[46].m*vec4f(2.68,-.2,12.30,1.)).xyz,
    vec3f(sign(p.x)*7.26,1.10,select(13.50,21.9,p.z>17.7)));
  let powers=array<f32,7>(f.lamps.x,f.lamps.y,1.55*f.lamps.z,2.6,1.45,f.lamps.w,1.3);
  var energy=0.;
  var moment=vec3f(0);
  for(var i=0;i<7;i++){
    let r=lamps[i]-p;
    let d2=dot(r,r);
    if d2<10.&&powers[i]>0.&&(inAir||dot(n,r)>0.){
      let facing=select(n,r*inverseSqrt(max(d2,1e-8)),inAir);
      let power=powers[i]*(1.-smoothstep(4.,10.,d2))*lightSample(p,facing,r);
      energy+=power;
      if inAir {moment+=facing*power;}
    }
  }
  return practicalPower*vec4f(moment,energy);
}
fn practicalEnergy(p:vec3f,n:vec3f)->f32{return practicalAt(p,n,false).w;}
fn tubeTint(p:vec3f)->vec3f{
  return mix(vec3f(1.,.80,.62),vec3f(.62,.88,1.),smoothstep(4.,16.,p.z));
}
fn tubeFalloff(d:vec3f)->f32{
  let d2=dot(d,d);
  return (1.-smoothstep(49.,110.,d2))*mix(tubeSideGain,1.,clamp(d.y*inverseSqrt(.001+d2),0.,1.));
}
// The primary strip uses a pair of stratified samples or a screen-space
// visibility estimate. Other active strips contribute shadowed transport
// at the patch itself. No free-standing fill, sky or ambient term.
fn stripSpectrum(p:vec3f,source:vec3f)->vec3f{
  // Every strip uses the same symmetric distribution along its axis.
  let d=source-p;
  let t=abs(d.z)*inverseSqrt(.12+d.y*d.y+.08*d.x*d.x);
  // Keep a central lobe directly under the diffuser as well as angled light.
  let intensity=.2+1.05*(1.-smoothstep(.23,.54,t))+1.95*smoothstep(.37,.74,t)*(1.-smoothstep(1.12,2.,t));
  return tubeTint(source)*intensity;
}
// Incident light at the particle center. Keep the direction for curved
// casings. Smoke and small chips use only the integrated color.
struct AirLight { rgb:vec3f, moment:vec3f }
fn airEnergy(c:vec3f)->f32{return dot(c,vec3f(.2126,.7152,.0722));}
fn airLight(p:vec3f,solid:bool)->AirLight{
  let lamps=practicalAt(p,vec3f(0),true);
  var energy=practicalTint*lamps.w;
  var moment=airEnergy(practicalTint)*lamps.xyz;
  var live=0xfffu&~u32(f.anim.w);
  while live!=0u{
    let i=firstTrailingBit(live);
    live&=live-1u;
    let source=vec3f(select(-3.1,3.1,(i&1u)!=0u),2.70,stripRows[i>>1u]);
    let d=source-p;
    if d.y<=0.||dot(d,d)>=110.{continue;}
    let a=d-vec3f(0,0,.59);
    let b=d+vec3f(0,0,.59);
    let taps=lightSample(p,normalize(a),a)+lightSample(p,normalize(b),b);
    let power=stripSpectrum(p,source)*(.5*stripPower*tubeFalloff(d)*taps);
    energy+=power;
    if solid {moment+=normalize(d)*airEnergy(power);}
  }
  if f.beamOrigin.w>0.{
    let d=f.beamOrigin.xyz-p;
    let toward=d*inverseSqrt(max(dot(d,d),1e-8));
    let power=beamEnergy(p,toward);
    energy+=power;
    if solid {moment+=toward*airEnergy(power);}
  }
  return AirLight(select(min(vec3f(1.1),energy),energy,solid),moment);
}
fn illuminate(p:vec3f,n:vec3f,source:vec3f,seed:u32,receiver:bool,shift:f32,
              fresh:bool,sampled:ptr<function,vec3f>)->vec4f{
  let off=u32(f.anim.w);
  if off==4095u{return vec4f(0);}
  let d=source-p;
  let white=stripSpectrum(p,source);
  let d2=dot(d,d);
  let direct=white*min(5.,tubeFalloff(d)*keyPower*max(0.,dot(normalize(d),n))/(.36+d2));
  var y=direct;
  if !receiver {
    // Cover four quarters on acquisition, then two halves per visit.
    let xi=fract(random01(seed+6u)+shift);
    let offset=select(1.18,.59,fresh)*xi-.59;
    let l=source+vec3f(0.,0.,offset-.59);
    let r=source+vec3f(0.,0.,offset+.59);
    var taps=lightSample(p,n,l-p)+lightSample(p,n,r-p);
    if fresh {
      let ds=vec3f(0.,0.,.59);
      taps=.5*(taps+lightSample(p,n,l+ds-p)+lightSample(p,n,r+ds-p));
    }
    y=white*(.5*stripPower*tubeFalloff(d))*taps;
  }
  *sampled=select(y,vec3f(0),receiver);
  var others=0xfffu&~(off|circuit(source));
  while others!=0u{
    let i=firstTrailingBit(others);
    others&=others-1u;
    let center=vec3f(select(-3.1,3.1,(i&1u)!=0u),2.70,stripRows[i>>1u]);
    let delta=center-p;
    if dot(delta,delta)>=110.||dot(n,delta)<=0.{continue;}
    y+=stripSpectrum(p,center)*stripPower*tubeFalloff(delta)*lightSample(p,n,delta);
  }
  return vec4f(min(y,vec3f(12)),select(0.,lum(direct),receiver));
}
@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) tid:vec3u){
  let step=f.gi.x;
  let compact=step>=4u && f.changedHi.w==0. && f.reactive.y==0.;
  let job=gatherJob(tid.x,step,compact);
  let i=job.x;
  if i>=arrayLength(&mesh){return;}
  let v=mesh[i];let id=u32(v.p.w);
  if id>=arrayLength(&objects){return;}
  let obj=objects[id];
  if obj.tint.w<.5 {observations[i]=Observation(vec4f(0),vec3f(0),0u,vec4f(0),vec4f(0));return;}
  let old=observations[i];
  let keep=step>=4u && job.z!=step%job.y && old.powers!=0u;
  if keep && f.reactive.y==0.{return;}
  var p=(obj.m*vec4f(v.p.xyz,1.)).xyz;
  var n=(obj.m*vec4f(v.n.xyz,0.)).xyz;
  if id==0u {
    let j=(vec4u(v.skin.x)>>vec4u(0,8,16,24))&vec4u(255);
    let m=skinMatrix(j,unpack4x8unorm(v.skin.y));
    let vm=f.camera*f.weapon;
    p=(vm*vec4f(vec4f(v.p.xyz,1)*m,1)).xyz;
    n=(vm*vec4f(vec4f(v.n.xyz,0)*m,0)).xyz;
    if dot(n,f.eye.xyz-p)<0.{n=-n;}
  }
  if dot(n,n)<.0001{return;}
  n=normalize(n);
  let origin=p+.005*n;
  let switched=stripChanged(p);
  if keep && !switched {
    if lampChanged(p) {
      let key=unpack2x16float(old.powers).x;
      observations[i].powers=pack2x16float(vec2f(key,practicalEnergy(origin,n)));
    }
    return;
  }
  let axis=select(vec3f(0,1,0),vec3f(0,0,1),abs(n.y)>.95);
  let u=normalize(cross(n,axis));let b=cross(n,u);
  // Retain rays while their receiver stays still. Restart a short sequence
  // after substantial motion. Moving props still cast into the live BVH.
  let first=step==0u||old.powers==0u;
  let travel=distance(p,old.pose.xyz);
  let moving=smoothstep(.0005,.018,travel);
  let refresh=first||travel>.085;
  let cursor=select(u32(old.pose.w),0u,refresh);
  let batches=select(1u,2u,refresh);
  let visit=select(step,4u+(step-4u)/job.y,step>=4u);
  let seed=i*29u;
  if f.transportMode.x>0.{
    for(var k=0u;k<batches;k++){
      let seq=f32((cursor+k)%16384u);
      var pair=vec4u(0);
      for(var j=0u;j<2u;j++){
        let a=(f32(j)+fract(random01(seed)+seq*.754877666))*.5;
        let phi=6.2831853*fract(random01(seed+4u)+seq*.569840296+.381966*f32(j));
        let dir=n*sqrt(1.-a)+sqrt(a)*(cos(phi)*u+sin(phi)*b);
        let hit=rangeHit(origin,dir,20.,false);
        let l=makeLink(hit,random01(seed+11u+j+(cursor+k)*345679u));
        pair[2u*j]=l.x;pair[2u*j+1u]=l.y;
      }
      newLinks[i*linkPairs+(cursor+k)%linkPairs]=pair;
    }
  }
  let stratum=f32(reverseBits(visit))*2.32830644e-10;
  let screenShadow=id!=0u && n.y>.18 && p.y<2.;
  let source=stripCenter(origin);
  // Geometric links survive a switch. Only reuse direct samples from the
  // same strip. Reserve index 12 for a blackout, even under the nearest tube.
  let fixture=select(firstTrailingBit(circuit(source)),12u,u32(f.anim.w)==4095u);
  let packed=u32(unpack2x16float(old.powers).x*2048.);
  let fresh=first || (packed>>7u)!=fixture;
  let prior=select(packed&127u,0u,fresh||refresh);
  let samples=min(126u,prior+select(1u,2u,fresh));
  var sampled=vec3f(0);
  let light=illuminate(origin,n,source,seed,screenShadow,stratum,fresh,&sampled);
  let direct=max(vec3f(0),light.rgb-sampled);
  let white=stripSpectrum(origin,source);
  let a=max(1./f32(samples),select(.22,.26,id==0u)*moving);
  let sampledPower=select(mix(old.direct.w,sampled.g/white.g,select(a,1.,fresh)),0.,screenShadow);
  let y=direct+white*sampledPower;
  // Camera pixels have their own fine shadow test. A secondary ray hitting
  // this patch needs its own visibility, even when off screen.
  var outgoing=y;
  if screenShadow && light.a>0.{
    let delta=source-origin;
    let dist=length(delta);
    if rangeHit(origin,delta/dist,dist-.045,true).ids.x!=0u {
      outgoing=max(vec3f(0),outgoing-white*(light.a/max(.00001,lum(white))));
    }
  }
  let history=f32((fixture<<7u)|samples)/2048.;
  let power=pack2x16float(vec2f(select(history,1.+light.a,screenShadow),practicalEnergy(origin,n)));
  let slope=select((y-old.irradiance.xyz)/max(1.,f32(step)-old.irradiance.w),vec3f(0),first||switched);
  observations[i]=Observation(vec4f(y,f32(step)),slope,power,vec4f(p,f32(cursor+batches)),vec4f(outgoing,sampledPower));
}

fn linkedEnergy(l:vec2u,reset:bool)->vec3f{
  if l.x==0u{return vec3f(0);}
  let obs=observations[l.x];
  if obs.powers==0u{return vec3f(0);}
  let lit=obs.direct.rgb+practicalTint*unpack2x16float(obs.powers).y;
  let y=lit+select(previousIndirect[l.x].rgb,vec3f(0),reset);
  return min(unpack4x8unorm(l.y).rgb*y,vec3f(2.));
}

@compute @workgroup_size(64)
fn exchange(@builtin(global_invocation_id) tid:vec3u){
  let i=tid.x;
  if i>=arrayLength(&mesh){return;}
  let obs=observations[i];
  if obs.powers==0u||f.transportMode.x==0.{newIndirect[i]=vec4f(0);return;}
  let step=f.gi.x;
  let prior=previousIndirect[i];
  let reset=step==0u||f.reactive.w>0.;
  let updated=obs.irradiance.w==f32(step);
  if !updated&&!reset&&f.reactive.y==0.&&prior.w<=0.{
    newIndirect[i]=prior;return;
  }
  let count=min(u32(obs.pose.w),linkPairs);
  var sum=vec3f(0);
  for(var j=0u;j<count;j++){
    let pair=links[i*linkPairs+j];
    sum+=linkedEnergy(pair.xy,reset)+linkedEnergy(pair.zw,reset);
  }
  let indirect=diffuseGain*sum/f32(max(1u,count));
  let weight=select(max(.12,2./max(1.,obs.pose.w)),1.,reset||prior.w>0.||f.reactive.y>0.);
  let extra=select(max(0.,prior.w-1.),2.,reset||f.reactive.y>0.);
  newIndirect[i]=vec4f(mix(prior.rgb,indirect,weight),extra);
}

@compute @workgroup_size(64)
fn estimate(@builtin(global_invocation_id) tid:vec3u){
  let i=tid.x;
  if i>=arrayLength(&mesh){return;}
  let v=mesh[i];let id=u32(v.p.w);
  if id>=arrayLength(&objects){return;}
  let obs=observations[i];
  let age=f32(f.gi.x)-obs.irradiance.w;
  let diffuse=incoming[i];historyOut[i]=diffuse;
  var y=lighting(obs)+diffuse.rgb;
  let near=adjacent[i];
  // Filter observations across the one-ring before slope extrapolation.
  // Adjacent flat faces have distinct vertex IDs along hard edges.
  var smoothSum=vec3f(0);var mass=0.;
  for(var j=0u;j<4u;j++){
    let u=mesh[near[j]];
    let weight=max(0.,dot(v.n.xyz,u.n.xyz))/(1.+distance(u.p.xyz,v.p.xyz)*2.);
    smoothSum+=weight*(lighting(observations[near[j]])+incoming[near[j]].rgb);mass+=weight;
  }
  y=(y*2.+smoothSum)/(2.+mass);
  if age>0. && obs.powers!=0u {
    var avg=vec3f(0);var spread=vec3f(0);
    for(var j=0u;j<4u;j++){avg+=.25*observations[near[j]].slope.xyz;}
    for(var j=0u;j<4u;j++){spread+=.25*abs(observations[near[j]].slope.xyz-avg);}
    let rho=paintAt(v.uv,2.);
    let p=(objects[id].m*vec4f(v.p.xyz,1)).xyz;
    let proximity=clamp(5.*(distance(p,f.eye.xyz)-.55),0.,6.);
    for(var c=0u;c<3u;c++){
      let own=obs.slope[c];let s=100./(.1+y[c]);
      let weights=patchNet(min(vec4f(6),vec4f(abs(own),abs(avg[c]),spread[c],abs(own-avg[c]))*s),
          vec4f(min(6.,y[c]),rho[c],proximity,age*.1),vec4f(0));
      y[c]+=clamp(age*dot(weights,vec2f(own,avg[c])),-.15*y[c],.15*y[c]);
    }
  }
  let key=unpack2x16float(obs.powers).x-1.;
  let share=clamp(key/(lum(y)+.0001),0.,1.);
  var state=share;
  // On a switch, tag patches with an appreciable change in solved energy.
  // The single writer for vertex i still has its previous result here.
  if f.reactive.y!=0. {
    let old=lum(bounce[i].rgb);
    if abs(lum(y)-old)>.015*(.16+old+lum(y)) {state=-1.-share;}
  }
  bounce[i]=vec4f(max(y,vec3f(0)),state);
}

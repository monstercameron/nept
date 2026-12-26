// The reconstruction alpha stores -1 - attenuation on a crossing. Use the
// attenuation for lighting and next frame's history, the sign only for TAA.
fn shadowValue(s:f32)->f32{return select(s,-1.-s,s<0.);}
fn inside(q:vec2i)->bool{return all(q>=vec2i(0))&&all(q<vec2i(f.size.xy));}
// One area-light sample per 2x2 pixel block. The alpha channel carries
// 0 for a missing sample, 1 for visible light and 2 for blocked light.
fn receivesShadow(p:vec4f,n:vec3f)->bool{
  return p.w>1. && n.y>.18 && p.y<2. && u32(f.anim.w)!=4095u;
}
const stripRows=array<f32,6>(-1.2,5.7,10.5,16.35,21.6,26.1);
fn stripRow(z:f32)->u32{
  return u32(z>2.25)+u32(z>8.10)+u32(z>13.425)+u32(z>18.975)+u32(z>23.85);
}
// Each set bit removes one physical source. The active set is shared by
// surface transport, shadow visibility, the tubes, haze and secondary hits.
fn circuit(p:vec3f)->u32{return 1u<<(stripRow(p.z)*2u+u32(p.x>0.));}
fn liveStrip(p:vec3f)->bool{return (u32(f.anim.w)&circuit(p))==0u;}
fn stripChanged(p:vec3f)->bool{
  if f.reactive.w==0. {return false;}
  // A secondary strip can also disappear. A switch invalidates all areas
  // within the finite support of the changed emitter, including soft edges.
  var change=u32(f.anim.w)^u32(f.reactive.z);
  while change!=0u{
    let index=firstTrailingBit(change);
    let delta=p.xz-vec2f(select(-3.1,3.1,(index&1u)!=0u),stripRows[index>>1u]);
    if dot(delta,delta)<121. {return true;}
    change&=change-1u;
  }
  return false;
}
fn stripCenter(p:vec3f)->vec3f{
  let row=stripRow(p.z);
  let right=p.x>0.;
  let nearest=vec3f(select(-3.1,3.1,right),2.70,stripRows[row]);
  let off=u32(f.anim.w);
  if (off&circuit(p))==0u||off==4095u {return nearest;}
  // Find the nearest active row on each side. Even and odd bits refer
  // to left and right, so this takes a constant number of bit operations.
  let lower=(1u<<((row+1u)*2u))-1u;
  var best=1e6;
  var center=nearest;
  for(var side=0u;side<2u;side++){
    let activeMask=(~off)&(0x555u<<side);
    if activeMask==0u {continue;}
    let lo=activeMask&lower;
    let hi=activeMask&~lower;
    let before=stripRows[min(firstLeadingBit(lo)>>1u,5u)];
    let after=stripRows[min(firstTrailingBit(hi)>>1u,5u)];
    let z=select(after,before,hi==0u||(lo!=0u&&abs(p.z-before)<abs(p.z-after)));
    let x=select(-3.1,3.1,side==1u);
    let d=vec2f(x,z)-p.xz;
    if dot(d,d)<best{best=dot(d,d);center=vec3f(x,2.70,z);}
  }
  return center;
}
fn shadowChanged(p:vec3f)->bool{
  if stripChanged(p){return true;}
  if f.changedLo.w==0.{return false;}
  // The shadow cone is narrow close to the receiver. Bound the offset at
  // the far side of the changed box, plus the origin bias.
  let t=clamp((f.changedHi.y-p.y+.01)/(2.70-p.y),0.,1.);
  let pad=vec4f(.01+.09*t,.01,.01+.32*t,0.);
  let region=BoxNode(f.changedLo-pad,f.changedHi+pad);
  return boxHit(region,p,reciprocal(stripCenter(p)-p),1.);
}
fn displayChanged(p:vec3f,q:vec2i)->bool{
  if stripChanged(p){return true;}
  if f.changedLo.w==0. {return false;}
  // Bound the screen-space contact taps near a removed or returned
  // caster. Their footprint extends outside the ceiling-light shadow.
  let z=dot(p-f.eye.xyz,f.camera[2].xyz);
  let span=clamp(f.size.x*.064/max(.1,z),3.,28.);
  let radius=(span+2.)*z/(f.lens[0].x*f.size.x*.5);
  let margin=vec4f(vec3f(radius),0.);
  let nearby=BoxNode(f.changedLo-margin,f.changedHi+margin);
  return shadowChanged(p)||boxHit(nearby,p,reciprocal(f.eye.xyz-p),min(1.,1.6/max(.1,z)));
}
override firstStripBlocker:bool=false;
fn stripShadow(p:vec3f,n:vec3f,offset:vec2f,share:f32)->f32{
  if share<=0. {return 0.;}
  let light=stripCenter(p)+vec3f(.18*offset.x,0.,.64*offset.y);
  let origin=p+n*.008;
  let delta=light-origin;
  if dot(delta,n)<=0.{return 0.;}
  // Only visibility matters here. Reflections still use the nearest surface.
  let occluder=rangeHit(origin,normalize(delta),length(delta)-.045,firstStripBlocker);
  if occluder.ids.x==0u{return 0.;}
  return share;
}
// The ray target stores exactly the active phase of the full-resolution grid.
fn phaseOffset()->vec2i{return vec2i(i32(f.gi.x&1u),i32((f.gi.x>>1u)&1u));}
@fragment fn trace(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let q=vec2i(pixel.xy)*2+phaseOffset();
  if !inside(q){return vec4f(0);}
  let p=textureLoad(positionMap,q,0);
  let base=textureLoad(baseMap,q,0);
  if p.w==0.{return vec4f(0);}
  let n=unpackNormal(textureLoad(normalMap,q,0).xy);
  // A Cranley-Patterson rotation per cell and a low-discrepancy progression
  // across frames prevent bright fragments from clustering in space and time.
  // A 31-step lattice visits each of its points at every 2x2 phase
  // before repeating. Reserve distinct hashes for cells and ray dimensions.
  let seed=(u32(q.x/2)+u32(q.y/2)*8192u)*7u;
  let sampleIndex=f32(f.gi.x%31u);
  let offset=fract(vec2f(random01(seed+3u),random01(seed+4u))+
                   sampleIndex*vec2f(10./31.,12./31.))-.5;
  let material=textureLoad(irradianceMap,q,0).a;
  var sampleFlag=1.;
  if receivesShadow(p,n){sampleFlag+=stripShadow(p.xyz,n,offset,stripShare(material));}
  if reflectivity(base.w)<=0.{return vec4f(0.,0.,0.,sampleFlag);}
  let rough=materialRoughness(material);
  let spec=reflect(normalize(p.xyz-f.eye.xyz),n);
  let jitter=fract(vec3f(random01(seed),random01(seed+1),random01(seed+2))+
                   sampleIndex*vec3f(5./31.,6./31.,9./31.))-.5;
  let d=normalize(spec+rough*rough*jitter);
  let hit=rangeHit(p.xyz+n*.009,d,30.,false);
  return vec4f(rayColor(hit),sampleFlag);
}
fn lum(c:vec3f)->f32{return dot(c,vec3f(.2126,.7152,.0722));}
fn dist3(x:vec3f,y:vec3f)->f32{return length(x-y)/(.05+lum(x)+lum(y));}
@fragment fn reconstruct(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let q=vec2i(pixel.xy);
  let p=textureLoad(positionMap,q,0);
  let parity=(q&vec2i(1))^phaseOffset();
  let raw=select(vec4f(0),textureLoad(rayMap,q/2,0),all(parity==vec2i(0)));
  let nr=textureLoad(normalMap,q,0);
  let n=unpackNormal(nr.xy);

  let glossy=reflectivity(textureLoad(baseMap,q,0).w)>0.;
  let receiver=receivesShadow(p,n);
  if p.w==0.||(!glossy && !receiver){return vec4f(0);}
  var blocked=0.;var shadowMass=0.;var closeSum=0.;var closeMass=0.;
  var nearSum=vec3f(0);var wideSum=vec3f(0);var nearMass=0.;var mass=0.;var moment=0.;
  var balanced=vec4f(0);
  for(var y=-2+parity.y;y<=2;y+=2){for(var x=-2+parity.x;x<=2;x+=2){
    let uv=q+vec2i(x,y);
    if !inside(uv){continue;}
    let item=textureLoad(rayMap,uv/2,0);
    if item.a==0.{continue;}
    let other=textureLoad(positionMap,uv,0);
    if other.a!=p.a || abs(dot(other.xyz-p.xyz,n))>.035 {continue;}
    if dot(unpackNormal(textureLoad(normalMap,uv,0).xy),n)<.94 {continue;}
    let r=x*x+y*y;
    let w=exp(-.34*f32(r));
    blocked+=w*(item.a-1.);shadowMass+=w;
    if r<=2 {closeSum+=item.a-1.;closeMass+=1.;}
    if !glossy || reflectivity(textureLoad(baseMap,uv,0).w)<=0.{continue;}
    if robustSample {balanced+=vec4f(item.rgb,1.)*(w/(.12+lum(item.rgb)));}
    wideSum+=w*item.rgb;mass+=w;moment+=w*lum(item.rgb)*lum(item.rgb);
    if r<=2 {
      let a=select(select(.5,1.,r==1),2.,r==0);
      nearSum+=a*item.rgb;nearMass+=a;
    }
  }}
  let uv=pixel.xy+nr.zw;
  let motion=length(nr.zw);
  let cell=clamp(vec2i(uv),vec2i(0),vec2i(f.size.xy)-1);
  let last=textureLoad(lastPosition,cell,0);
  let valid=f.gi.y>0u&&!stripChanged(p.xyz)&&inside(vec2i(uv))&&last.a==p.a&&(p.a!=2.||distance(last.xyz,p.xyz)<.04)&&motion<12.;
  let history=textureLoad(lastReflection,cell,0);
  let current=blocked/max(.0001,shadowMass);
  var shadow=0.;
  if receiver {
    let tight=select(current,closeSum/max(1.,closeMass),closeMass>0.);
    let keep=valid && !shadowChanged(p.xyz);
    let a=vec4f(current,tight,select(current,shadowValue(history.a),keep),f32(keep));
    let b=vec4f(shadowMass*.4,f32(raw.a>0.),min(1.,motion/12.),abs(a.z-current));
    // A convex blend of equal candidates is independent of both learned gates.
    shadow=current;
    if current!=tight || current!=a.z {
      let gates=shadowNet(a,b,vec4f(0));
      shadow=mix(mix(current,tight,gates.x),a.z,gates.y*a.w);
    }
    shadow=recordShadow(q,p.xyz,n,a,b,shadow);
  }
  if nearMass==0. {
    return vec4f(select(vec3f(0),history.rgb,glossy&&valid&&motion<.5),shadow);
  }
  let wide=wideSum/mass;let local=nearSum/nearMass;
  let robust=balanced.rgb/max(.00001,balanced.a);
  let fresh=select(local,robust,robustSample);
  let rough=materialRoughness(textureLoad(irradianceMap,q,0).a);
  let prev=select(wide,history.rgb,valid);
  let level=lum(wide);
  let sd=sqrt(max(0.,moment/mass-level*level))/(.05+level);
  let a=vec4f(min(raw.a,1.),select(0.,rough,robustSample),clamp(sd,0.,1.),min(4.,motion*.1));
  let b=min(vec4f(4.),vec4f(f32(valid),level,dist3(fresh,local),dist3(local,wide)));
  let c=min(vec4f(4.),vec4f(dist3(prev,local),sd,nearMass*.125,mass*.1));

  let weights=roomNet(a,b,c);
  return vec4f(fresh*weights.x+local*weights.y+wide*weights.z+prev*weights.w,shadow);
}

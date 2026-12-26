// Short exposures are evaluated in linear light after the static solution.
// They never enter the diffuse feedback loop or the reflection history.
struct Transient {
  center:vec4f, velocity:vec4f, tint:vec4f, extra:vec4f,
}
@group(0) @binding(36) var<storage,read> effects:array<Transient>;
@group(0) @binding(37) var impulseWrite:texture_storage_2d<r32float,write>;
@group(0) @binding(38) var impulseRead:texture_2d<f32>;

// Each luminous group gets one octahedral map. Trace in the same BVH as
// the overhead strips, including the current transforms and NeDO triangles.
@compute @workgroup_size(8,8)
fn impulseDepth(@builtin(global_invocation_id) tid:vec3u){
  let side=textureDimensions(impulseWrite).x;
  if any(tid.xy>=vec2u(side)){return;}
  let uv=(vec2f(tid.xy)+.5)*2./f32(side)-1.;
  let light=effects[tid.z].center;
  let hit=rangeHit(light.xyz,unpackNormal(uv),light.w,false);
  textureStore(impulseWrite,vec2i(tid.xy+vec2u(0,tid.z*side)),vec4f(hit.t));
}
fn pulseVisibility(index:u32,ray:vec3f,d:f32,cosine:f32)->f32{
  let side=i32(textureDimensions(impulseRead).x);
  let uv=(packNormal(ray)*.5+.5)*f32(side)-.5;
  let a=vec2i(floor(uv));
  let b=a+1;
  let off=vec2i(0,i32(index)*side);
  let lo=clamp(a,vec2i(0),vec2i(side-1))+off;
  let hi=clamp(b,vec2i(0),vec2i(side-1))+off;
  let z=vec4f(textureLoad(impulseRead,lo,0).r,textureLoad(impulseRead,vec2i(hi.x,lo.y),0).r,
      textureLoad(impulseRead,vec2i(lo.x,hi.y),0).r,textureLoad(impulseRead,hi,0).r);
  let bias=.004+(.7+2.7*(1.-cosine)/max(.2,cosine))*d/f32(side);
  let visible=smoothstep(vec4f(d-1.6*bias),vec4f(d-.32*bias),z);
  let t=fract(uv);
  return mix(mix(visible.x,visible.y,t.x),mix(visible.z,visible.w,t.x),t.y);
}

// The hands and pistol are camera-relative geometry outside the hall BVH.
// Project their current skinned triangles back from the muzzle just while
// firing. Use the same projection to shadow the receiver in pulseShading.
@group(0) @binding(39) var gunDepth:texture_depth_2d;
@group(0) @binding(40) var compareGun:sampler_comparison;
fn gunProject(p:vec3f)->vec4f{
  let d=p-effects[0].center.xyz;
  let z=-dot(d,f.camera[2].xyz);
  return vec4f(dot(d,f.camera[0].xyz)*.68,dot(d,f.camera[1].xyz)*.68,z-.025,z);
}
@vertex fn gunShadow(v:Vertex)->@builtin(position) vec4f{
  let m=skinMatrix(v.joints,v.weights);
  let world=f.camera*f.weapon*vec4f(vec4f(v.p.xyz,1)*m,1.);
  return gunProject(world.xyz);
}
fn muzzleVisibility(p:vec3f,n:vec3f)->f32{
  let clip=gunProject(p+.0017*n);
  if clip.w<=.025 || any(abs(clip.xy)>vec2f(clip.w)){return 1.;}
  let uv=.5+clip.xy/clip.w*vec2f(.5,-.5);
  let z=clip.z/clip.w-.00048;
  let hw=1.18/vec2f(textureDimensions(gunDepth));
  let h=hw*vec2f(1,-1);
  return .25*(textureSampleCompareLevel(gunDepth,compareGun,uv+hw,z)+textureSampleCompareLevel(gunDepth,compareGun,uv-hw,z)
      +textureSampleCompareLevel(gunDepth,compareGun,uv+h,z)+textureSampleCompareLevel(gunDepth,compareGun,uv-h,z));
}

// GGX distribution, correlated Smith visibility and Schlick Fresnel. Widen
// highlights by the emitter's apparent radius at the receiving surface.
fn pulseRadius(r:f32)->f32{return select(select(.034,.105,r>2.),.39,r>6.);}
fn pulseAttenuation(d2:f32,r:f32)->f32{
  let soft=pulseRadius(r);
  let falloff=1.-d2/(r*r);
  return falloff*falloff/(d2+soft*soft*4.);
}
fn pulseShading(q:vec2i,point:vec4f,source:Transient,index:u32)->vec3f{
  let delta=source.center.xyz-point.xyz;
  let r=source.center.w;
  let d2=dot(delta,delta);
  if point.w==0.||d2>=r*r||d2<1e-8{return vec3f(0);}
  let d=sqrt(d2);let l=delta/d;
  let n=unpackNormal(textureLoad(normalMap,q,0).xy);
  let nl=dot(n,l);
  if nl<=0.{return vec3f(0);}
  let packed=textureLoad(irradianceMap,q,0).w;
  if packed<0.{return vec3f(0);}
  var vis=pulseVisibility(index,-l,d,nl);
  if index==0u && f.size.z>0. && point.w==1. {vis*=muzzleVisibility(point.xyz,n);}
  if vis==0.{return vec3f(0);}
  let rough=materialRoughness(packed);
  let a=textureLoad(baseMap,q,0);
  let metal=smoothstep(.238,.32,reflectivity(a.w));
  let v=normalize(f.eye.xyz-point.xyz);
  let h=(l+v)*inverseSqrt(max(1e-6,dot(l+v,l+v)));
  let nv=max(.005,dot(n,v));let nh=clamp(dot(n,h),0.,1.);
  let f0=mix(vec3f(.04),clamp(a.rgb*1.5,vec3f(.06),vec3f(.95)),metal);
  let F=f0+(1.-f0)*pow(clamp(1.-dot(v,h),0.,1.),5.);
  let soft=pulseRadius(r);
  let alpha=clamp(rough*rough+.35*soft/d,.085,1.);
  let a2=alpha*alpha;
  let denom=1.-nh*nh*(1.-a2);
  let D=a2/(denom*denom);
  let G=.5/(nl*sqrt(nv*nv*(1.-a2)+a2)+nv*sqrt(nl*nl*(1.-a2)+a2));
  let brdf=(1.-F)*(1.-metal)*a.rgb+F*D*G;
  let attenuation=pulseAttenuation(d2,r);
  return source.tint.rgb*brdf*(nl*vis*attenuation);
}

struct EffectVertex {
  @builtin(position) clip:vec4f,
  @location(0) uv:vec2f,
  @location(1) @interpolate(flat) index:u32,
  @location(2) @interpolate(flat) depth:f32,
  @location(3) @interpolate(flat) center:vec3f,
  @location(4) @interpolate(flat) normal:vec3f,
  @location(5) @interpolate(flat) incident:vec3f,
}
@vertex fn effectQuad(@builtin(vertex_index) vertex:u32,@builtin(instance_index) index:u32)->EffectVertex {
  let item=effects[index];
  var center=item.center.xyz;
  var normal=vec3f(0);
  if item.velocity.w==6. {
    let m=objects[u32(item.tint.x)].m;
    center=(m*vec4f(center,1)).xyz;
    normal=(m*vec4f(item.velocity.xyz,0.)).xyz;
  }else if item.velocity.w==7. {
    let ids=vec3u(center);
    let a=mesh[ids.x].p.xyz;let b=mesh[ids.y].p.xyz;let c=mesh[ids.z].p.xyz;
    center=a*item.velocity.x+b*item.velocity.y+c*item.velocity.z;
    normal=normalize(cross(b-a,c-a));
  }
  let p=f.vp*vec4f(center,1);
  let radius=item.center.w;
  let plane=vec2f(f.lens[0].x,f.lens[1].y);
  let uv=vec2f(f32(vertex&1u),f32((vertex>>1u)&1u))*2.-1.;
  let kind=u32(item.velocity.w);
  var xy=p.xy/max(.03,p.w);
  if kind==0u {
    // Conservative screen bounds of a point-light sphere.
    let extent=(plane+abs(xy))*radius/max(.03,p.w-radius);
    let lo=clamp(xy-extent,vec2f(-1),vec2f(1));
    let hi=clamp(xy+extent,vec2f(-1),vec2f(1));
    xy=select(mix(lo,hi,uv*.5+.5),uv,p.w<radius);
  }else if p.w<.035 {
    xy=vec2f(2);
  }else if kind==2u {
    let motion=min(.012,item.extra.x+.003);
    let end=f.vp*vec4f(item.center.xyz-item.velocity.xyz*motion,1);
    let line=(xy-end.xy/max(.03,end.w))*f.size.xy*.5;
    let axis=line*inverseSqrt(max(.000001,dot(line,line)));
    let width=max(.86,radius*plane.x*f.size.x*.65/p.w);
    let along=(uv.x-1.)*.5*line+axis*uv.x*width;
    xy+=(along+vec2f(-axis.y,axis.x)*uv.y*width)*2./f.size.xy;
  }else{
    var corners=uv;
    if kind==4u{
      let a=item.extra.x;
      corners=mat2x2f(cos(a),sin(a),-sin(a),cos(a))*vec2f(.46*uv.x,uv.y);
    }
    xy+=corners*max(plane*radius/p.w,vec2f(1.4)/f.size.xy);
  }
  var incident=vec3f(0);
  let solid=kind==4u||kind==8u||kind==9u;
  if (kind==3u||kind==10u||solid)&&p.w>=.035 {
    let light=particleLight(center,solid);
    incident=light.rgb;
    // Only decals use the normal field for a geometric normal.
    if solid {normal=light.moment/max(1e-6,airEnergy(incident));}
  }
  return EffectVertex(vec4f(xy,0,1),uv,index,p.w,center,normal,incident);
}

fn plumeNoise(st:vec2f)->f32{
  let p=vec2u(vec2i(floor(st)));
  let t=fract(st);let w=t*t*(3.-2.*t);
  let a=p.x+157u*p.y;
  return mix(mix(random01(a),random01(a+1u),w.x),mix(random01(a+157u),random01(a+158u),w.x),w.y);
}
// Turbulent gas with a hot core and cooler lobes. Fix the seed through
// recoil so the flame evolves continuously over the brief exposure.
fn flashColor(uv:vec2f,gain:f32,seed:f32)->vec3f{
  let x=uv*(1.+.58*(1.-gain));
  let r=length(x);
  let angle=atan2(x.y+.00001,x.x)+seed*2.39;
  let cloud=x*4.+vec2f(seed*13.,-2.*gain);
  let n=.6*plumeNoise(cloud)+.27*plumeNoise(cloud*2.6)+.13*plumeNoise(cloud*6.);
  let flare=pow(max(0.,.5+.5*sin(5.*angle+2.8*n+sin(angle*3.))),3.);
  let flame=.29+.41*flare+.34*(n-.45);
  let edge=1.-smoothstep(.16,1.,r/max(.07,flame));
  let gas=vec3f(24.,6.3,.55)*edge*edge*(.22+1.6*n);
  let core=vec3f(67.,46.,19.)*exp(-65.*r*r);
  let scatter=vec3f(1.12,.31,.052)*exp(-5.8*r*r)*(1.-smoothstep(.68,1.,r));
  return (core+gas+scatter)*gain;
}

// Small rotating bodies use a finite cylindrical case or an oval grenade.
// Shade the curved normal in world space with the local illumination.
fn smallBody(item:Transient,uv:vec2f,gap:f32,incident:vec3f,moment:vec3f)->vec4f{
  let grenade=item.velocity.w==9.;
  let axis=item.velocity.xyz;
  let along=vec2f(dot(f.camera[0].xyz,axis),dot(f.camera[1].xyz,axis));
  let extent=length(along);
  // A case seen down its axis projects to a disk, even when the axis
  // projects to zero and therefore has no usable screen-space tangent.
  let t=select(vec2f(1,0),along/max(.0001,extent),extent>.0001);
  let across=vec2f(-t.y,t.x);
  let y=dot(uv,t);let x=dot(uv,across);
  let w=select(.32,.53,grenade);
  let cap=select(.59,.26,grenade)*extent;
  let offset=y-clamp(y,-cap,cap);
  let local=vec2f(x,offset)/w;
  let r=dot(local,local);
  if r>=1.{discard;}
  let z=sqrt(1.-r);
  if gap+z*w*item.center.w<0.{discard;}
  let xy=t*local.y+across*local.x;
  let n=xy.x*f.camera[0].xyz+xy.y*f.camera[1].xyz-z*f.camera[2].xyz;
  let strength=length(moment);
  let l=moment/max(strength,.0001);
  let v=normalize(f.eye.xyz-item.center.xyz);
  let h=(l+v)*inverseSqrt(max(1e-8,dot(l+v,l+v)));
  let band=1.-smoothstep(.025,.064,abs(y+.46*extent));
  let metal=select(vec3f(.59,.32,.085),vec3f(.24,.20,.17),item.tint.r==49.);
  var rho=select(metal*(1.-.65*band),vec3f(.108,.124,.052),grenade);
  if grenade&&y>.46*extent{rho=vec3f(.33,.29,.19);}
  let beam=clamp(strength,0.,1.);
  let nl=max(0.,dot(n,l));
  let diffuse=mix(.25,nl,beam);
  let spec=beam*nl*pow(max(0.,dot(n,h)),select(26.,13.,grenade));
  let light=incident*(rho*diffuse+spec*mix(rho,vec3f(1.),.35)*2.);
  return vec4f(light,1.);
}

// The vertex stage supplies one flat color across the quad. Transient
// lights use the same visibility maps as the surrounding surfaces.
fn particleLight(p:vec3f,solid:bool)->AirLight {
  var sum=airLight(p,solid);
  for(var i=0u;i<u32(effects[0].extra.w);i++){
    let light=effects[i];
    let d=p-light.center.xyz;
    let d2=dot(d,d);
    if d2>=light.center.w*light.center.w {continue;}
    var visibility=1.;
    if d2>1e-6 {visibility=pulseVisibility(i,d*inverseSqrt(d2),sqrt(d2),1.);}
    let window=max(0.,1.-d2/(light.center.w*light.center.w));
    let falloff=select(window*window/(.48+d2),pulseAttenuation(d2,light.center.w),solid);
    let power=light.tint.rgb*(visibility*falloff);
    sum.rgb+=power;
    if solid {sum.moment-=d*(inverseSqrt(max(d2,1e-8))*airEnergy(power));}
  }
  return sum;
}

fn chipColor(item:Transient,age:f32,radius:f32,soft:f32,incident:vec3f)->vec4f{
  let a=soft*(1.-smoothstep(.67,1.,age))*(1.-smoothstep(.68,1.,radius));
  let light=min(incident,vec3f(1.8))*(.5+.28*sin(item.extra.x));
  return vec4f(a*item.tint.rgb*light,a);
}

fn driftingGas(item:Transient,uv:vec2f,incident:vec3f,gap:f32)->vec4f{
  let age=item.tint.w;
  let cloud=item.velocity.w==10.;
  let fuel=item.velocity.w==5.;
  let duration=select(age*item.extra.y,age,cloud);
  let seed=item.extra.x;
  let angle=seed+duration*select(.83,-.97,fract(seed)>.5);
  let axis=mat2x2f(cos(angle),sin(angle),-sin(angle),cos(angle));
  let point=axis*(uv-vec2f(.11,.74)*duration);
  let base=point*1.8+vec2f(seed,.39*seed);
  let roll=vec2f(plumeNoise(base),plumeNoise(base+4.1))-.5;
  let st=base+roll*.72;
  let n=.48*plumeNoise(st)+.29*plumeNoise(st*2.27)+
        .16*plumeNoise(st*4.63-duration)+.07*plumeNoise(st*9.71+duration);
  let radius=length(uv);
  let volume=1.-smoothstep(.61,1.,radius);
  let front=item.center.w*sqrt(max(0.,1.-radius*radius));
  let soft=smoothstep(0.,item.center.w,gap+front*.82);
  let body=(n-.48)*1.64+.64-radius;
  let density=smoothstep(-.18,.57,body)*volume*soft;
  if density<=.001{discard;}
  if cloud{
    let heat=item.tint.y;
    let burn=smoothstep(.02,.74,body+heat*.52-.28);
    let t=heat*burn;
    let flame=vec3f(1.,.034+.31*t*t,.002+.104*pow(t,4.));
    let emission=flame*item.tint.r*burn*(.21+1.38*n);
    let soot=vec3f(.053,.043,.033)*min(vec3f(2.7,1.26,.8),incident);
    let opacity=item.tint.b*density;
    return vec4f(opacity*(emission+soot),opacity);
  }
  if fuel{
    let hot=vec3f(1.,.09+.36*n,.037*n);
    return vec4f(item.tint.r*hot*density*(.45+1.75*n),0.);
  }
  let alpha=density*(1.-age)*(.36+.44*n);
  let scattered=item.tint.rgb*min(incident,vec3f(4.2));
  return vec4f(scattered*alpha,alpha);
}

// Intersect the view ray with the same expanding pressure front that hits
// props and fabric. At a surface the grazing shell compresses airborne dust.
// Offset the incoming image at the wave, leaving the sight and HUD sharp.
fn pressureWarp(uv:vec2f)->vec3f{
  let count=u32(f.controls.y);
  if count==0u{return vec3f(0);}
  let point=textureLoad(positionMap,vec2i(uv*f.size.xy),0);
  if point.w<=1.{return vec3f(0);}
  let toSurface=point.xyz-f.eye.xyz;
  let depth=length(toSurface);
  let ray=toSurface/depth;
  var displacement=vec2f(0);
  var dust=0.;
  let first=select(0u,1u,f.size.z>0.);
  for(var i=0u;i<count;i++){
    let light=effects[first+i];
    let center=light.velocity.xyz-f.eye.xyz;
    let radius=light.extra.x;
    let along=dot(center,ray);
    let axis=ray*along-center;
    let offset=length(axis);
    let d=radius-offset;
    let halfChord=sqrt(max(0.,d*(radius+offset)));
    if along+halfChord<0.||along-halfChord>depth||radius<.04 {continue;}
    let band=.11+.045*radius;
    let rim=exp(-pow(abs(d)/band,2.));
    let contact=(length(toSurface-center)-radius)/(band*1.45);
    let front=exp(-contact*contact);
    let strength=(1.-smoothstep(.18,1.18,radius/light.extra.y));
    let shift=(rim-.57*exp(-pow(abs(d-1.6*band)/band,2.))+.64*front);
    let direction=vec2f(dot(axis,f.camera[0].xyz),-dot(axis,f.camera[1].xyz));
    displacement+=direction/max(.01,offset)*vec2f(f.lens[0].x,f.lens[1].y)*(.009*strength*shift);
    dust+=strength*(.17*front+.085*rim);
  }
  let shifted=clamp(uv+displacement,.5/f.size.xy,1.-.5/f.size.xy);
  let hit=textureLoad(positionMap,vec2i(shifted*f.size.xy),0);
  if hit.w==1. || length(hit.xyz-f.eye.xyz)<depth*.67{return vec3f(0);}
  return vec3f(shifted-uv,dust);
}

// Premultiplied blending lets luminous particles add radiance while the
// softer smoke and debris obscure part of the surface behind them.
@fragment fn transientColor(s:EffectVertex)->@location(0) vec4f{
  let q=vec2i(s.clip.xy);
  let item=effects[s.index];
  let kind=u32(item.velocity.w);
  let point=textureLoad(positionMap,q,0);
  if kind==0u {return vec4f(pulseShading(q,point,item,s.index),0);}
  let uv=s.uv;let radius=length(uv);
  let depth=dot(point.xyz-f.eye.xyz,f.camera[2].xyz);
  let gap=select(depth-s.depth,100.,point.w==0.);
  if kind==6u||kind==7u{return scar(item,point,s.center,s.normal,q);}
  if kind==8u||kind==9u{return smallBody(item,uv,gap,s.incident,s.normal);}
  if kind==10u||kind==3u||kind==5u{
    if radius>=1.||gap < -item.center.w||(point.w==1. && gap<0.){discard;}
    return driftingGas(item,uv,s.incident,gap);
  }
  if gap<0. {discard;}
  if kind==1u {
    return vec4f(flashColor(uv,item.tint.r,item.extra.x),0);
  }
  let age=item.tint.a;
  let soft=smoothstep(0.,item.center.w,gap);
  if kind==2u {
    let core=(1.-smoothstep(.0,1.,abs(uv.y)))*smoothstep(-1.,.82,uv.x);
    let tip=1.-smoothstep(.78,1.,uv.x);
    return vec4f(item.tint.rgb*(core*core*tip*soft),0);
  }
  if radius>=1.{discard;}
  if kind==4u{return chipColor(item,age,radius,soft,s.incident);}
  return vec4f(0);
}

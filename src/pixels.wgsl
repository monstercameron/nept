fn projectPoint(p:vec3f,m:mat4x4f)->vec2f{
  let clip=m*vec4f(p,1.);
  return (clip.xy/max(.0001,clip.w)*vec2f(.5,-.5)+.5)*f.viewport.xy;
}
fn inside(q:vec2i)->bool{return all(q>=vec2i(0)) && all(q<vec2i(f.viewport.xy));}
fn fresnel(c:vec3f,metal:f32,cosine:f32)->vec3f{
  let x=mix(vec3f(.04),c,metal);
  return x+(1.-x)*pow(clamp(1.-cosine,0.,1.),5.);
}

// Independent stochastic reference, one sample per frame. Accumulate while static.
fn pathTrace(origin:vec3f,dir:vec3f,normal:vec4f,albedo:vec4f,metal:f32,seed:u32)->vec3f{
  var p=origin;var n=normal.xyz;var d=dir;var base=albedo;var m=metal;var r=normal.w;
  var sum=vec3f(0);var beta=vec3f(1);var specular=true;
  for(var j=0u;j<4u;j++){
    let k=hash(seed+j*983u);
    if specular {sum+=beta*base.rgb*base.w;}
    sum+=beta*base.rgb*(1.-m)*direct(p,n,k);
    let spec=reflect(d,n);
    let diffuse=hemi(n,rnd(k+23),rnd(k+63));
    specular=rnd(k+83)<m;
    if specular {
      d=normalize(spec+r*r*diffuse);
      beta*=fresnel(base.rgb,1.,dot(n,spec));
    }else{
      d=diffuse;beta*=base.rgb;
    }
    p+=n*.005;
    let h=intersectScene(p,d,50.,false);
    if h.tri==0xffffffffu {sum+=beta*sky(d); break;}
    p+=d*h.t;
    let t=tris[h.tri];let v=verts[t.x];
    n=normalize(v.n.xyz*h.bary.x+verts[t.y].n.xyz*h.bary.y+verts[t.z].n.xyz*h.bary.z);
    if dot(n,d)>0. {n=-n;}
    base=vec4f(v.c.rgb,v.extra.x);m=v.c.w;r=v.n.w;
    if f.flags.z==3u {
      let uv=v.extra.zw*h.bary.x+verts[t.y].extra.zw*h.bary.y+verts[t.z].extra.zw*h.bary.z;
      base=vec4f(surfaceColor(uv,v.extra.y),v.extra.x);
    }
  }
  return sum;
}

fn screenTrace(p:vec3f,d:vec3f)->vec3f{
  for(var i=1u;i<=28u;i++){
    let q=p+d*(.07*f32(i)+.006*f32(i*i));
    let uv=vec2i(projectPoint(q,f.vp)+f.jitter.xy);
    if !inside(uv) {break;}
    let z=textureLoad(posTex,uv,0);
    if z.w!=0. && distance(z.xyz,q)<.12+.007*f32(i) {
      return textureLoad(litTex,uv,0).rgb;
    }
  }
  return sky(d);
}
fn retained(q:vec2i,rough:f32)->bool{
  let k=i32(f.flags.x);
  if rough<.07 || f.flags.y==0u || f.info.x>=2u {return true;}
  if f.flags.y==1u {return ((q.x+q.y+k)&1)==0;}
  return (q.x&1)+2*(q.y&1)==(k&3);
}
@fragment fn trace(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let q=vec2i(pixel.xy);
  let p=textureLoad(posTex,q,0);
  if f.info.x!=4u && f.flags.w==3u {
    return vec4f(pow(textureLoad(baseTex,q,0).rgb,vec3f(1./2.2)),1.);
  }
  if f.info.x!=4u && f.flags.w==1u {return vec4f(0);}
  if p.w==0. {return vec4f(sky(viewDirection(pixel.xy)),1.);}
  let nr=textureLoad(normTex,q,0);let c=textureLoad(baseTex,q,0);
  let lit=textureLoad(litTex,q,0);
  let n=normalize(nr.xyz);let d=normalize(p.xyz-f.eye.xyz);
  let seed=hash(u32(q.x)+u32(q.y)*8192u+f.flags.x*823719u);
  if f.info.x==4u {return vec4f(pathTrace(p.xyz,d,nr,c,lit.a,seed),1.);}
  if lit.a<.05 || c.a>0. {return vec4f(lit.rgb,1.);}
  if !retained(q,nr.w) {
    var support=false;
    for(var j=-1;j<=1;j++){for(var i=-1;i<=1;i++){
      let xy=q+vec2i(i,j);
      if inside(xy) && retained(xy,nr.w) && textureLoad(posTex,xy,0).w==p.w &&
        dot(n,textureLoad(normTex,xy,0).xyz)>.94 {support=true;}
    }}
    if support {return vec4f(0);}
  }
  let spec=reflect(d,n);
  var env=vec3f(0);
  if f.info.x==3u {env=screenTrace(p.xyz+n*.01,spec);}
  else {
    let samples=select(2u,1u,nr.w<.07);
    for(var j=0u;j<samples;j++){
      let u=hemi(n,rnd(seed+j*13u),rnd(seed+j*13u+1));
      let ray=normalize(spec+nr.w*nr.w*1.75*u);
      let h=intersectScene(p.xyz+n*.005,ray,50.,false);
      env+=radiance(h,ray)/f32(samples);
    }
  }
  let F=fresnel(c.rgb,lit.a,-dot(n,d));
  // A finite studio key also contributes specular highlights.
  let l=normalize(f.lamp.xyz-p.xyz);
  let highlight=pow(max(0.,dot(spec,l)),mix(320.,24.,nr.w))*1.5;
  return vec4f(lit.rgb+F*(env+highlight),1.);
}

fn lum(c:vec3f)->f32{return dot(c,vec3f(.2126,.7152,.0722));}
fn dist3(x:vec3f,y:vec3f)->f32{return length(x-y)/(.05+lum(x)+lum(y));}
@fragment fn reconstruct(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let q=vec2i(pixel.xy);
  let p=textureLoad(posTex,q,0);let raw=textureLoad(rayTex,q,0);
  let nr=textureLoad(normTex,q,0);
  if f.info.x==4u {
    let a=1./(1.+min(f.viewport.z,1023.));
    return mix(textureLoad(history,q,0),raw,a);
  }
  if f.flags.w==1u {return vec4f(nr.xyz*.5+.5,1.);}
  if f.flags.w==3u {return raw;}
  if f.flags.w==2u {
    return select(vec4f(raw.rgb*.16,1.),select(vec4f(.015,.13,.29,1),vec4f(.96,.49,.13,1),raw.a>0.),
                  textureLoad(litTex,q,0).a>.05);
  }
  if p.a==0. || textureLoad(litTex,q,0).a<.05 || nr.w<.07 || f.info.x>=2u {return raw;}
  var nearSum=vec3f(0);var wideSum=vec3f(0);var nearMass=0.;var mass=0.;var moment=0.;
  for(var y=-2;y<=2;y++){for(var x=-2;x<=2;x++){
    let uv=q+vec2i(x,y);
    if !inside(uv) || textureLoad(posTex,uv,0).a!=p.a {continue;}
    let item=textureLoad(rayTex,uv,0);
    if item.a==0. || dot(textureLoad(normTex,uv,0).xyz,nr.xyz)<.94 {continue;}
    let r=x*x+y*y;
    let w=exp(-.34*f32(r));
    wideSum+=w*item.rgb;mass+=w;moment+=w*lum(item.rgb)*lum(item.rgb);
    if r<=2 {
      let a=select(select(.5,1.,r==1),2.,r==0);
      nearSum+=a*item.rgb;nearMass+=a;
    }
  }}
  if nearMass==0. {return vec4f(textureLoad(litTex,q,0).rgb,1);}
  let wide=wideSum/mass;let local=nearSum/nearMass;
  let fresh=select(local,raw.rgb,raw.a!=0.);
  let previous=p.xyz+select(vec3f(0),f.prior.xyz-f.motion.xyz,p.a>1024.);
  let uv=projectPoint(previous,f.lastVP)+f.jitter.zw;
  let motion=length(uv-pixel.xy+f.jitter.xy-f.jitter.zw);
  let last=textureLoad(oldPos,vec2i(uv),0);
  let valid=f.flags.x>0u && inside(vec2i(uv)) && last.a==p.a && distance(last.xyz,previous)<.06 && motion<12.;
  let prev=select(wide,textureLoad(history,vec2i(uv),0).rgb,valid);
  let level=lum(wide);
  if f.info.x==1u {
    let change=length(wide-prev)/(.055+.5*(level+lum(prev)));
    return vec4f(mix(wide,prev,.81*max(0.,1.-change*change*1.6)/(1.+.105*motion)),1.);
  }
  let sd=sqrt(max(0.,moment/mass-level*level))/(.05+level);
  let a=vec4f(raw.a,0.,clamp(sd,0.,1.),min(4.,motion*.1));
  let b=min(vec4f(4.),vec4f(f32(valid),level,dist3(fresh,local),dist3(local,wide)));
  let c=min(vec4f(4.),vec4f(dist3(prev,local),sd,nearMass*.125,mass*.1));
  var weights=vec4f(0);
  if f.flags.z==1u {weights=bayNet(a,b,c);} else {weights=roomNet(a,b,c);}
  return vec4f(fresh*weights.x+local*weights.y+wide*weights.z+prev*weights.w,1.);
}
@fragment fn present(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  var c=textureLoad(resultTex,vec2i(pixel.xy),0).rgb;
  if f.flags.w==0u || f.info.x==4u {
    let v=max(vec3f(0),c*f.viewport.w);
    c=pow(clamp((v*(2.51*v+.03))/(v*(2.43*v+.59)+.14),vec3f(0),vec3f(1)),vec3f(1./2.2));
  }
  return vec4f(c,1.);
}

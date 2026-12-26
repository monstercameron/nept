@group(0) @binding(41) var prints:texture_2d<f32>;
fn ink(color:vec3f)->vec3f{
  let gray=dot(color,vec3f(.2126,.7152,.0722));
  return mix(vec3f(gray),color,panelSaturation)*.9;
}
fn paintAt(uv:vec2f,lod:f32)->vec3f{
  if uv.x < -3.5 {return vec3f(uv.y);}
  if uv.x < -1.5 {return ink(textureSampleLevel(prints,linear,uv+vec2f(3,0),lod).rgb);}
  return textureSampleLevel(albedo,linear,uv,lod).rgb;
}

struct RangeMaterial {
  base:vec3f, props:vec3f, normal:vec3f, floorSurface:bool
}

fn rangeMaterial(s:Surface)->RangeMaterial{
  let t=s.uv*2048.;
  let floorSurface=s.p.y< -1.249 && t.x>1536. && t.y<1024.;
  let view=normalize(f.eye.xyz-s.p);
  var n=normalize(s.n);
  if dot(n,view)<0. {n=-n;}

  let dx=dpdx(s.p);let dy=dpdy(s.p);
  let u=dpdx(s.uv);let w=dpdy(s.uv);
  let rx=cross(dy,n);let ry=cross(n,dx);
  let tangent=rx*u.x+ry*w.x;
  let bitangent=rx*u.y+ry*w.y;
  let scale=inverseSqrt(max(1e-15,max(dot(tangent,tangent),dot(bitangent,bitangent))));

  // The two floor slabs and cast wall are stacked in the right column.
  // The stall planks and bench tops share a row below the viewmodel and banners.
  let stone=t.x>=1536. && t.y<1536.;
  let bench=insideTile(t,vec2f(512,1024),vec2f(1024,1280));
  let wood=bench || insideTile(t,vec2f(0,1024),vec2f(512,1536));
  var uv=s.uv;
  var grain=vec3f(0);
  var depth=0.;
  var weight=0.;
  let area=dot(dx,rx);
  if s.id!=0u && (wood || stone) {
    // Estimate the relief footprint before displacement, in layout units.
    // Leave a filtering margin inside each tile, including at coarse mips.
    let span=max(abs(u),abs(w))*2048.;
    let footprint=max(span.x,span.y);
    let facing=dot(n,view);
    weight=(1.-smoothstep(.65,2.,footprint))*smoothstep(.14,.38,facing);
    let origin=floor(t/512.)*512.;
    let size=vec2f(512.,select(512.,256.,bench));
    let inset=clamp(span,vec2f(1.25),vec2f(16.));
    let lo=(origin+inset)/2048.;
    let hi=(origin+size-inset)/2048.;
    uv=clamp(uv,lo,hi);
    if weight>0. {
      // normal.jpg packs XY and height. White is flush, black is 35 mm
      // below the mesh. Prefilter height to suppress JPEG noise in the pits.
      let lod=log2(max(1.,footprint));
      let h=textureSampleLevel(bump,linear,uv,lod+1.).b;
      depth=(1.-h)*.035;
      // Divide the cotangents by signed projected area to recover dUV/metre.
      // Follow the eye ray into the surface, limiting travel in deep cracks.
      let ray=vec2f(dot(tangent,view),dot(bitangent,view));
      let shift=ray*(depth*sign(area)/max(1e-12,abs(area)*facing));
      let travel=shift*4096.;
      let offset=shift*(weight*inverseSqrt(1.+dot(travel,travel)/16.)); // 4 texel limit
      uv=clamp(uv-offset,lo,hi);

      // The atlas also has 256-unit mineral and wood detail tiles. Their
      // RGB stores tone and two slopes, centered at sRGB 128 (linear .216).
      // Fade across the wrap and sample with an explicit, continuous LOD.
      let local=fract(uv*32.);
      let edge=.5-abs(local-.5);
      let fade=smoothstep(0.,.05,min(edge.x,edge.y));
      let tile=vec2f(select(4.,5.,wood),4.);
      let st=(tile+clamp(local,vec2f(.02),vec2f(.98)))/8.;
      let micro=textureSampleLevel(albedo,linear,st,log2(max(2.,footprint*8.))).rgb;
      grain=(micro-.216)*(weight*fade);
    }
  }

  // The filtered depth gradient supplies broad bump slopes. Bound steep
  // joints so the normal atlas still carries the fine surface orientation.
  let slope=(rx*dpdx(depth)+ry*dpdy(depth))*(sign(area)/max(1e-12,abs(area)));
  let relief=slope*(weight*.16*inverseSqrt(1.+4.*dot(slope,slope)));

  // Retain the original anisotropic filtering and coverage biases on all three maps.
  let detail=f32(coverageSamples-1);
  var base=textureSampleBias(albedo,linear,uv,-.72*detail).rgb;
  var props=textureSampleBias(orm,linear,uv,-.5*detail).rgb;
  var xy=textureSampleBias(bump,linear,uv,-.25*detail).rg*2.-1.;
  if s.uv.x < -1.5 {
    props=vec3f(1.,.72,0.);
    xy=vec2f(0);
    base=vec3f(s.uv.y);
    if s.uv.x < -3.5 && s.p.y < -1.23 && n.y>.98 {
      // Neutral, matte floor paint retains the aggregate and wear of the
      // underlying concrete. No mirror term or pigment from the posters.
      let st=vec2f(.752,.252)+.246*fract((s.p.zx+vec2f(4.81,8.45))*.4);
      let tile=textureSampleGrad(albedo,linear,st,dx.zx*.0984,dy.zx*.0984).rgb;
      let aggregate=clamp((lum(tile)-.15)*1.8,-.3,.16);
      base*=1.+aggregate;
      xy=textureSampleGrad(bump,linear,st,dx.zx*.0984,dy.zx*.0984).rg-.5;
      let side=abs(s.p.x);
      let rim=max(side-2.78,s.p.z+1.382);
      let fade=1.-smoothstep(-.006,.006,rim);
      base*=mix(.24,1.,fade);
    }
    if s.uv.x > -3.5{
      let st=s.uv+vec2f(3.,0.);
      base=ink(textureSampleGrad(prints,linear,st,u,w).rgb);
      props.g=.54;
    }
  }
  if s.uv.x<0. && s.id==0u {
    base=vec3f(.89,.95,1.)*s.uv.y;props=vec3f(.94,.46,.63);xy=vec2f(0);
  }
  base*=1.+grain.r*1.15;
  xy+=grain.gb*2.;
  let mapped=(xy.x*tangent+xy.y*bitangent)*scale;
  n=normalize(n+(mapped+relief)*select(surfaceRelief,polish,floorSurface));
  return RangeMaterial(base,props,n,floorSurface);
}

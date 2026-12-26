// The hit normal belongs to the rest pose. Choose an axis there so rolling
// props don't change grain direction as they rotate through world up.
fn scarTangent(item:Transient)->vec3f{
  if item.velocity.w==7. {
    // Follow the horizontal yarns through both halves of a deformed quad.
    let ids=vec3u(item.center.xyz);
    let a=mesh[ids.x];let b=mesh[ids.y];let c=mesh[ids.z];
    return normalize((b.p.xyz-a.p.xyz)*(c.uv.y-a.uv.y)-(c.p.xyz-a.p.xyz)*(b.uv.y-a.uv.y));
  }
  let local=item.velocity.xyz;
  let up=select(vec3f(0,1,0),vec3f(0,0,1),abs(local.y)>.9);
  return normalize((objects[u32(item.tint.x)].m*vec4f(cross(up,local),0.)).xyz);
}

fn scarCoverage(distanceToEdge:f32,aa:f32)->f32{
  return 1.-smoothstep(-aa,aa,distanceToEdge);
}

fn scar(item:Transient,point:vec4f,anchor:vec3f,n:vec3f,q:vec2i)->vec4f{
  if point.w!=item.tint.x+1. {discard;}
  let cloth=item.velocity.w==7.;
  let radius=item.center.w;
  let normal=normalize(n);
  let offset=anchor-f.eye.xyz;
  if !cloth && dot(normal,offset)>=0. {discard;}
  // Half-float positions can jump by millimeters downrange. Use them only
  // for occlusion, allowing half a mantissa step along the hit normal.
  let tolerance=.00049*dot(abs(normal),abs(point.xyz));
  let gap=(abs(dot(point.xyz-anchor,normal))-tolerance)/radius;
  if gap>.42 {discard;}

  // Reconstruct the exact sample ray on the impact plane. Both coverage
  // layers use the same fixed offsets as draw(), even during camera motion.
  let layer=u32(q.y)/u32(f.size.y);
  let pixel=vec2f(q)+.5+samplePosition(layer)-vec2f(0,f32(layer)*f.size.y);
  let plane=(pixel/f.size.xy-.5)*vec2f(2.,-2.)/vec2f(f.lens[0].x,f.lens[1].y);
  let ray=f.camera[2].xyz+plane.x*f.camera[0].xyz+plane.y*f.camera[1].xyz;
  let facing=dot(ray,normal);
  if abs(facing)<.015 {discard;}
  let depth=dot(offset,normal)/facing;
  let d=(depth*ray-offset)/radius;
  if depth<=0. || dot(d,d)>1. {discard;}

  let t=scarTangent(item);
  let b=cross(normal,t);
  let uv=vec2f(dot(d,t),dot(d,b));
  let v=-normalize(ray);
  let nv=abs(dot(v,normal));
  let face=select(normal,-normal,facing>0.);
  let footprint=2.*depth/(radius*f.size.y*f.lens[1].y*sqrt(max(.08,nv)));
  let aa=clamp(.63*footprint,.012,.46);
  let seed=bitcast<u32>(item.tint.y)^u32(item.tint.x);
  let shift=vec2f(random01(seed),random01(seed+1u))*97.;
  // Fade each octave before its cells become smaller than a pixel. The
  // transient pass runs in divergent control flow, so avoid derivatives.
  let coarse=1.-smoothstep(.14,.42,footprint);
  let fine=1.-smoothstep(.035,.13,footprint);
  let micro=1.-smoothstep(.012,.042,footprint);
  let flecks=(plumeNoise(uv*38.-shift)-.5)*micro;
  let grit=(plumeNoise(uv*12.+shift)-.5)*fine;
  let chips=(plumeNoise(uv*4.1+shift)-.5)*coarse+.48*grit+.17*flecks;
  let r=length(uv);
  let kind=item.tint.z;
  let wood=kind==10.||kind==16.;
  let paper=kind==12.||kind==13.||kind==18.||kind==22.||kind==23.;
  let metal=(kind>=7.&&kind<=9.)||kind==11.||kind==14.||kind==15.||kind==17.||
            (kind>=19.&&kind<=21.)||kind==24.||kind==25.||kind==27.;

  // Distances to the fracture and the opening in units of impact radius.
  var edge=r-.66+.42*chips;
  var bore=r-.34+.21*chips;
  var exposed=vec3f(.56,.525,.46)*max(.13,.92+.62*chips+.58*grit+.84*flecks);
  var soot=vec3f(.047,.038,.03);
  var halo=.40;
  var recess=.21;
  var fissure=0.;
  if metal {
    edge=r-.56+.23*chips+.11*grit;
    bore=r-.33+.08*chips;
    exposed=vec3f(.58,.67,.78)*(.91+.53*chips+.43*flecks);
    soot=vec3f(.019,.014,.025);
    halo=.77;
    recess=.15;
  }else if wood {
    // Long broken grain, with pale torn splinters outside a charred bore.
    let fiber=(plumeNoise(uv*vec2f(4.,48.)-shift)-.5)*micro;
    let grain=(plumeNoise(uv*vec2f(2.8,15.)+shift)-.5)*fine+.44*fiber;
    edge=length(uv*vec2f(.76,1.21))-.60+.25*chips+.41*grain;
    bore=length(uv*vec2f(.92,1.06))-.34+.16*chips+.18*grain;
    exposed=vec3f(.65,.39,.20)*max(.12,.94+.42*chips+.77*grain+.76*fiber);
    soot=vec3f(.058,.021,.006);
    halo=.61;
  }else if cloth||paper {
    // Torn warp and weft extend independently beyond the puncture.
    let warp=plumeNoise(uv*vec2f(17.,2.)+shift);
    let weft=plumeNoise(uv*vec2f(2.,17.)-shift);
    let yarn=(max(warp,weft)-.61)*fine;
    edge=r-.57+.36*chips-select(.27,.64,cloth)*yarn;
    bore=r-.365+.27*chips+.23*yarn;
    exposed=mix(vec3f(.86,.78,.59),textureLoad(baseMap,q,0).rgb,.22)*(1.+.74*yarn);
    halo=.24;
    recess=.035;
  }else{
    // Hairline fractures through the dust beyond the spalled concrete.
    let axis=uv/max(r,.35);
    let seam=abs(plumeNoise(axis*2.8+shift)-.54+.16*grit);
    fissure=.76*fine*scarCoverage(seam-.041,aa*2.4)*scarCoverage(r-.82+chips*.27,.12);
  }

  // Preserve a dark center when the entire mark spans only a few pixels.
  // Widen both boundaries together so the bright rim cannot fill the hole.
  let distant=smoothstep(.18,.50,footprint);
  bore-=.105*distant;
  edge-=.09*distant;

  // Keep the opening fixed while the bottom of the hole shifts with the
  // eye. The near wall occludes it at grazing angles. Turn the lip normal
  // outward along the rolled edge, inward along the crater wall.
  let parallax=vec2f(dot(t,v),dot(b,v))*recess/max(.42,nv);
  let bottom=scarCoverage(bore+length(uv-parallax)-r+.045,aa);
  let radial=(t*uv.x+b*uv.y)*inverseSqrt(max(.001,dot(uv,uv)));
  let slope=mix(-1.23,.84,smoothstep(-.20,.0,edge))+.42*chips+.55*grit;
  let bevel=normalize(face+radial*slope+cross(face,radial)*(.76*grit+.43*flecks));
  let light=normalize(stripCenter(anchor)-anchor);
  let incident=textureLoad(irradianceMap,q,0).rgb;
  let diffuse=.36+.91*max(0.,dot(bevel,light));
  let cavity=mix(.29,1.,smoothstep(-aa,.14+aa,bore));
  var rim=exposed*diffuse*cavity;
  if metal {
    let h=(light+v)*inverseSqrt(max(.0001,dot(light+v,light+v)));
    let spec=pow(max(0.,dot(bevel,h)),mix(9.,32.,coarse));
    let sky=smoothstep(-.28,.75,reflect(-v,bevel).y);
    rim*=mix(1.,.43+.94*sky,coarse);
    rim+=vec3f(.79,.87,.98)*spec*(.39+1.26*coarse)*cavity;
  }
  let wall=mix(exposed*(.036+.10*max(0.,dot(-radial,light))),vec3f(.004,.003,.003),bottom);
  let hole=scarCoverage(bore,aa);
  let chip=max(hole,scarCoverage(edge,aa));
  let ash=max(fissure,halo*scarCoverage(r+.24*chips-.76,.22));
  let alpha=chip+(1.-chip)*ash;
  let color=wall*hole+rim*(chip-hole)+soot*(alpha-chip);
  let mask=(1.-smoothstep(.18,.42,gap))*(1.-smoothstep(.88,1.,r));
  return vec4f(incident*color,alpha)*mask;
}

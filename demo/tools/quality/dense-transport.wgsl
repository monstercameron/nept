// Native reference only. Replace the gather body after the origin is known.
// A visit writes six independent hits. Each stores the full barycentric
// weights so a lucky vertex choice cannot dominate a bright, narrow edge.
fn referenceGather(i:u32,id:u32,step:u32,p:vec3f,n:vec3f,origin:vec3f,old:Observation){
  let seed = i*0x85ebca6bu + step*0x9e3779b9u + referenceSalt;
  let axis=select(vec3f(0,1,0),vec3f(0,0,1),abs(n.y)>.95);
  let u=normalize(cross(n,axis));
  let b=cross(n,u);
  for(var j=0u; j<referenceRays; j++){
    let a=(f32(j)+random01(seed+2u*j))/f32(referenceRays);
    let phi=6.28318530718*random01(seed+2u*j+1u);
    let dir=n*sqrt(1.-a)+sqrt(a)*(cos(phi)*u+sin(phi)*b);
    let hit=rangeHit(origin,dir,20.,false);
    // makeLink supplies only the same packed hit albedo and emitter exclusion.
    let albedo=makeLink(hit,.5).y;
    let at=i*linkPairs+2u*j;
    newLinks[at]=vec4u(hit.ids,albedo);
    newLinks[at+1u]=vec4u(bitcast<vec3u>(hit.bary),0u);
  }
  // Average the sampled primary fixture at every visit. Keep the same
  // receiver split and strip visibility convention as the camera shader.
  let receiver=id!=0u && n.y>.18 && p.y<2.;
  if frozenFixtures && step>0u && receiver {
    // Receiver key and center visibility are both deterministic.
    observations[i].irradiance.w=f32(step);
    return;
  }
  var sampled=select(vec3f(0),old.slope,frozenFixtures && step>0u);
  let light=illuminate(origin,n,seed+31u,receiver,0.,&sampled);
  let direct=select(mix(old.irradiance.rgb,light.rgb,1./f32(step+1u)),light.rgb,step==0u);
  var outgoing=direct;
  if receiver && light.a>0. {
    let source=stripCenter(origin);
    let delta=source-origin;
    let dist=length(delta);
    if rangeHit(origin,delta/dist,dist-.045,true).ids.x!=0u {
      let white=stripSpectrum(origin,source);
      outgoing=max(vec3f(0),direct-white*(light.a/max(.00001,lum(white))));
    }
  }
  var power=old.powers;
  if !frozenFixtures || step==0u {
    power=pack2x16float(vec2f(1.+light.a,practicalEnergy(origin,n)));
  }
  let secondary=select(vec3f(0),sampled,frozenFixtures);
  observations[i]=Observation(vec4f(direct,f32(step)),secondary,power,
    vec4f(p,f32(step+1u)),vec4f(outgoing,0.));
}

@compute @workgroup_size(64)
fn exchange(@builtin(global_invocation_id) tid:vec3u){
  let i=tid.x;
  if i>=arrayLength(&mesh){return;}
  if observations[i].powers==0u || f.transportMode.x==0. {
    newIndirect[i]=vec4f(0);
    return;
  }
  let step=f.gi.x;
  let first=step==0u;
  var sum=vec3f(0);
  for(var j=0u; j<referenceRays; j++){
    let at=i*linkPairs+2u*j;
    let link=links[at];
    if link.w==0u {continue;}
    let w=bitcast<vec3f>(links[at+1u].xyz);
    // Apply the same clamp at each endpoint before interpolation. This
    // integrates the sparse sampler's categorical vertex choice exactly.
    sum+=w.x*linkedEnergy(link.xw,first)
        +w.y*linkedEnergy(link.yw,first)
        +w.z*linkedEnergy(link.zw,first);
  }
  let sample=sum*(2.*diffuseGain/f32(referenceRays));
  let previous=select(previousIndirect[i].rgb,vec3f(0),first);
  let weight=1./max(1.,f32(step)-23.);
  newIndirect[i]=vec4f(mix(previous,sample,weight),0.);
}

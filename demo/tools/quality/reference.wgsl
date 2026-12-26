// Offline reference for the range's screen-space reconstruction. Same geometry,
// vertex-cache state, lights and BRDF as the interactive renderer. No feedback
// from shadow/reflection or display histories. Each subpixel gets its own rays.
@fragment fn referenceTrace(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let grid=f.gi.z;
  if grid==0u{return vec4f(0);}
  let q=vec2i(pixel.xy);
  let p=textureLoad(positionMap,q,0);
  if p.w==0.{return vec4f(0);}
  let n=unpackNormal(textureLoad(normalMap,q,0).xy);
  let receiver=receivesShadow(p,n);
  let glossy=reflectivity(textureLoad(baseMap,q,0).w)>0.;
  if !receiver && !glossy{return vec4f(0);}
  let material=textureLoad(irradianceMap,q,0).a;
  let rough=materialRoughness(material);
  let spec=reflect(normalize(p.xyz-f.eye.xyz),n);
  let inv=1./f32(grid*grid);
  let pixelID=u32(q.x)+u32(q.y)*8192u;
  let shift=vec3f(random01(pixelID+1u),random01(pixelID+2u),random01(pixelID+3u));
  var rgb=vec3f(0);
  var shadow=0.;
  for(var i=0u;i<grid*grid;i++){
    if receiver {
      let uv=(vec2f(f32(i%grid),f32(i/grid))+.5)/f32(grid);
      shadow+=stripShadow(p.xyz,n,uv-.5,stripShare(material));
    }
    if glossy {
      let point=vec3f((f32(i)+.5)*inv,f32(reverseBits(i))*2.32830644e-10,f32(i)*.61803399);
      let d=normalize(spec+rough*rough*(fract(point+shift)-.5));
      rgb+=rayColor(rangeHit(p.xyz+n*.009,d,30.,false));
    }
  }
  return vec4f(rgb,shadow)*inv;
}
@fragment fn referenceOutput(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  return textureLoad(displayNow,vec2i(pixel.xy),0);
}

// Native training tap. Pack the inputs *before* stabilization so candidate
// networks train through their own histories, independent of deployed weights.
struct DisplayDatum {color:u32,velocity:u32,flags:u32}
@group(0) @binding(31) var<storage,read_write> training:array<DisplayDatum>;
@fragment fn probeDisplay(@builtin(position) pixel:vec4f)->@location(0) vec4f{
  let q=vec2i(pixel.xy);
  let data=textureLoad(displayNow,q,0);
  let p=textureLoad(positionMap,q,0);
  let normal=textureLoad(normalMap,q,0);
  let v=normal.zw;
  let uv=pixel.xy+v;
  let prev=textureLoad(lastPosition,screenCell(vec2i(uv)),0);
  let valid=!(f.reactive.y>0. && textureLoad(baseMap,q,0).w<0.) && f.gi.y!=0u && p.w!=0. && length(v)<=48.
    && all(uv>=vec2f(.5)) && all(uv<=f.size.xy-.5)
    && p.w==prev.w && !shadowChanged(p.xyz)
    && (p.w!=2. || distance(p.xyz,prev.xyz)<=max(.028,.008*distance(f.eye.xyz,p.xyz)));
  let impulse=f.reactive.x>.002 || f.reactive.y>0.;
  let response=textureLoad(baseMap,q,0).w;
  let gloss=response>0.||response< -1.;
  let receiver=receivesShadow(p,unpackNormal(normal.xy));
  let mask=vec4f(f32(valid),select(0.,select(.5,1.,p.w==1.),impulse),f32(gloss),f32(receiver));
  let i=u32(q.y)*u32(f.size.x)+u32(q.x);
  training[i]=DisplayDatum(pack4x8unorm(data),pack2x16float(v),pack4x8unorm(mask));
  return data;
}

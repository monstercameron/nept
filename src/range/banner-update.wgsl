// Publish the same deformed surface to the NePT patch estimator, G-buffer
// and intersection cache. Preserve material IDs, gather schedule and UVs.
struct Packed { p:vec4f,n:vec4f,extra:vec4u }
struct Cloth { p:vec4f,n:vec4f,t:vec4f,uv:vec4f,previous:vec4f }
struct Triangle { p:vec4f,e:vec4f,f:vec4f }
@group(0) @binding(0) var<storage,read> cloth:array<Cloth>;
@group(0) @binding(1) var<storage,read> jobs:array<u32>;
@group(0) @binding(2) var<storage,read_write> vertices:array<Packed>;
@group(0) @binding(3) var<storage,read_write> faces:array<Triangle>;
override first:u32;

@compute @workgroup_size(64)
fn publish(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x;
    if i<arrayLength(&cloth) {
        let j=first+i;
        vertices[j].p=vec4f(cloth[i].p.xyz,vertices[j].p.w);
        vertices[j].n=vec4f(cloth[i].n.xyz,vertices[j].n.w);
    }
    if i<arrayLength(&jobs) {
        let j=jobs[i];
        let f=faces[j];
        let a=cloth[u32(f.p.w)-first].p.xyz;
        let b=cloth[u32(f.e.w)-first].p.xyz;
        let c=cloth[u32(f.f.w)-first].p.xyz;
        faces[j]=Triangle(vec4f(a,f.p.w),vec4f(b-a,f.e.w),vec4f(c-a,f.f.w));
    }
}

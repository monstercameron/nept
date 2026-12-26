// Diffuse camera path tracing. Each thread follows one path in continuous space.
using V = float3;
__device__ V add(V a,V b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ V sub(V a,V b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ V mul(V a,V b){return make_float3(a.x*b.x,a.y*b.y,a.z*b.z);}
__device__ V scale(V a,float s){return make_float3(a.x*s,a.y*s,a.z*s);}
__device__ float dot3(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ float lane(V a,int i){return i==0?a.x:i==1?a.y:a.z;}
__device__ float random01(unsigned &state){
    state=state*747796405u+2891336453u;
    unsigned word=((state>>((state>>28u)+4u))^state)*277803737u;
    return ((word^(word>>22u))>>8)*0x1p-24f;
}
__device__ float inv(float v){return 1.f/(fabsf(v)<1e-12f?1e-12f:v);}
__device__ float inside(float v){return fminf(1.f-1e-6f,fmaxf(1e-6f,v));}
__device__ V reciprocal(V d){return make_float3(inv(d.x),inv(d.y),inv(d.z));}
__device__ float entry(V p,V r,V lo,V hi,int &axis){
    V a=mul(sub(lo,p),r), b=mul(sub(hi,p),r);
    V q=make_float3(fminf(a.x,b.x),fminf(a.y,b.y),fminf(a.z,b.z));
    float near=fmaxf(q.x,fmaxf(q.y,q.z));
    float far=fminf(fmaxf(a.x,b.x),fminf(fmaxf(a.y,b.y),fmaxf(a.z,b.z)));
    axis=near==q.x?0:near==q.y?1:2;
    return near>0 && far>near?near:1e30f;
}
#ifndef BOX_COUNT
#define BOX_COUNT 1
#endif
// Scene slots 2..5 hold light and camera data. Extra box bounds follow.
__device__ float nearest_box(V p,V r,const V* scene,int &axis,int &object){
    float best=entry(p,r,scene[0],scene[1],axis);
    object=1;
    for(int j=1;j<BOX_COUNT;j++){
        int a;
        float t=entry(p,r,scene[4+2*j],scene[5+2*j],a);
        if(t<best){axis=a;object=j+1;best=t;}
    }
    return best;
}
__device__ int intersect(V &p,V d,const V* scene,V &normal){
    V r=reciprocal(d);
    V t=mul(sub(make_float3(d.x>0,d.y>0,d.z>0),p),r);
    // An exactly parallel ray never meets a wall on that axis.
    if(fabsf(d.x)<1e-12f) t.x=1e30f;
    if(fabsf(d.y)<1e-12f) t.y=1e30f;
    if(fabsf(d.z)<1e-12f) t.z=1e30f;
    float wall=fminf(t.x,fminf(t.y,t.z));
    int axis,object;
    float box=nearest_box(p,r,scene,axis,object);
    bool onbox=box<wall;
    if(!onbox) axis=wall==t.x?0:wall==t.y?1:2;
    float sign=lane(d,axis)>0?-1.f:1.f;
    normal=make_float3(axis==0?sign:0,axis==1?sign:0,axis==2?sign:0);
    p=add(p,scale(d,fminf(wall,box)));
    return (onbox?6*object:0)+axis*2+int((sign<0)!=onbox);
}
extern "C" __global__ void trace_paths(const V* camera, const V* scene,
    const V* colors, V* output, int* first, int pixels, int offset, int depth){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    int i=idx%pixels;
    unsigned state=unsigned(idx)+unsigned(offset)*unsigned(pixels);
    V lamp=scene[2], span=scene[3], power=scene[4];
    V p=camera[i], n;
    int face=intersect(p,sub(p,scene[5]),scene,n);
    if(idx<pixels) first[i]=face;
    bool visible=face==3 && p.x>=lamp.x && p.x<lamp.x+span.x &&
                  p.z>=lamp.z && p.z<lamp.z+span.z;
    V radiance=scale(power,visible?1.f:0.f);
    V throughput=make_float3(1,1,1);
    for(int k=0;k<depth;k++){
        throughput=mul(throughput,colors[face]);
        // Next-event estimation with one uniform ceiling-light point per vertex.
        // Only camera-visible emission is added separately to avoid double counting.
        V target=add(lamp,make_float3(span.x*random01(state),0,span.z*random01(state)));
        p=add(p,scale(n,1e-6f));
        // Roundoff at a room edge can otherwise start a ray outside the room.
        p=make_float3(inside(p.x),inside(p.y),inside(p.z));
        V delta=sub(target,p);
        float dist2=dot3(delta,delta);
        int ignored,object;
        float geom=dot3(n,delta)*delta.y;
        if(face!=3 && geom>0 && nearest_box(p,reciprocal(delta),scene,ignored,object)>=1.f){
            float weight=span.x*span.z*geom/(3.14159265f*dist2*dist2);
            radiance=add(radiance,scale(mul(throughput,power),weight));
        }
        // Cosine hemisphere about n via a point on the tangent unit sphere.
        float z=2*random01(state)-1+0x1p-24f, radius=sqrtf(fmaxf(0,1-z*z)), s,c;
        sincosf(6.28318531f*random01(state),&s,&c);
        V d=add(n,make_float3(radius*c,radius*s,z));
        if(dot3(d,n)<=0.f) d=n;
        if(k+1<depth) face=intersect(p,d,scene,n);
    }
    output[idx]=radiance;
}

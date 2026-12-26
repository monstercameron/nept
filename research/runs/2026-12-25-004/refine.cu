// Included after classic.cu so all ray intersections use the same geometry.
// A patch index is its original 9x9 parent followed by two subcell indices.
__device__ float fract01(float x){return x-floorf(x);}
__device__ int locate(V p, int face, const int* lut, int factor){
    int axis=(face%6)/2, n=9*factor;
    int a=min(n-1,max(0,int(lane(p,(axis+1)%3)*n)));
    int b=min(n-1,max(0,int(lane(p,(axis+2)%3)*n)));
    int parent=lut[81*face+(a/factor)*9+b/factor];
    return (parent*factor+a%factor)*factor+b%factor;
}
extern "C" __global__ void refine_view(const V* camera,const V* scene,const int* lut,
    int* ids,int factor){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    V p=camera[i],normal;
    int f=intersect(p,sub(p,scene[5]),scene[0],scene[1],normal);
    ids[i]=locate(p,f,lut,factor);
}
extern "C" __global__ void links(const V* centers,const V* normals,const int* faces,
    const int* lut,const V* scene,const float4* sobol,int* hits,int* missed,
    int factor,int spp,int seed){
    int i=blockIdx.x, parent=i/(factor*factor);
    int axis=(faces[parent]%6)/2, u=(axis+1)%3, v=(axis+2)%3;
    V n=normals[parent], center=centers[parent];
    float width=1.f/(9*factor);
    unsigned state=unsigned(seed)+i;
    float sx=random01(state),sy=random01(state),sz=random01(state),sw=random01(state);
    for(int j=threadIdx.x;j<spp;j+=blockDim.x){
        float4 q=sobol[j];
        float a=((i/factor)%factor+fract01(q.x+sx)-.5f*factor)*width;
        float b=(i%factor+fract01(q.y+sy)-.5f*factor)*width;
        V o=add(center,scale(n,1e-6f));
        o=add(o,make_float3(u==0?a:v==0?b:0,u==1?a:v==1?b:0,u==2?a:v==2?b:0));
        o=make_float3(inside(o.x),inside(o.y),inside(o.z));
        float r2=fract01(q.z+sz), radius=sqrtf(r2), s,c;
        sincosf(6.28318531f*fract01(q.w+sw),&s,&c);
        float tang=radius*c, bitang=radius*s;
        V d=add(scale(n,sqrtf(1.f-r2)),make_float3(u==0?tang:v==0?bitang:0,
            u==1?tang:v==1?bitang:0,u==2?tang:v==2?bitang:0));
        V normal;
        int face=intersect(o,d,scene[0],scene[1],normal);
        int hit=locate(o,face,lut,factor);
        if(hit<0){atomicAdd(missed,1);hit=-1;}
        hits[i*spp+j]=hit;
    }
}
// Reduce the list of visible neighbors without constructing a dense matrix.
extern "C" __global__ void gather_light(const int* hits,const V* radiance,V* output,int spp){
    int i=blockIdx.x, t=threadIdx.x;
    __shared__ float4 sums[256];
    V l=make_float3(0,0,0);
    int count=0;
    for(int j=t;j<spp;j+=256){
        int h=hits[i*spp+j];
        if(h>=0){l=add(l,radiance[h]);count++;}
    }
    sums[t]=make_float4(l.x,l.y,l.z,float(count));
    __syncthreads();
    for(int stride=128;stride;stride>>=1){
        if(t<stride){
            float4 a=sums[t], b=sums[t+stride];
            sums[t]=make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
        }
        __syncthreads();
    }
    if(t==0){
        float4 a=sums[0];
        output[i]=scale(make_float3(a.x,a.y,a.z),1.f/a.w);
    }
}

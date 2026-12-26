// Fit all four moving spheres in the 16:9 film aperture with square pixels.
// The square modes retain their original camera and projection.
__device__ V view_eye(const V* scene,int width,int height){
#ifdef ORBITAL
    return scene[5];
#else
    return width==height?scene[5]:make_float3(.5f,.38f,-.55f);
#endif
}
__device__ float film_top(int width,int height){
#ifdef ORBITAL
    return .44f+.5f*height/width;
#else
    return width==height?1.f:.32f+.5f*height/width;
#endif
}
__device__ float ray_pad(V eye,int width){
    return (.71f*(1.f-1.f/eye.z))/width+1.e-5f;
}
// One CUDA warp shares a pixel. Spend extra samples on glossy camera paths.
__device__ __forceinline__ void camera_samples(const V* scene,const float4* balls,
        const int* lut,const V* cache,V* output,const float4* sequence,int factor,
        int pixels,int rows,int index,bool glossy,int samples,unsigned phase);
extern "C" __global__ void adaptive_view(const V* scene,const float4* balls,const int* lut,
        const V* cache,V* output,const float4* sequence,int factor,int pixels,
        int rows,int flat_samples,int glossy_samples){
    int index=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(index>=pixels*rows) return;
    int x=index%pixels,y=index/pixels;
    V eye=view_eye(scene,pixels,rows);
    V center=make_float3((x+.5f)/pixels,film_top(pixels,rows)-(y+.5f)/pixels,1e-6f);
    V ray=unit(sub(center,eye));
    bool glossy=false;
    #pragma unroll
    for(int j=0;j<4;j++){
        glossy |= metal_t(eye,ray,balls[j],j,ray_pad(eye,pixels))<10.f;
    }
    camera_samples(scene,balls,lut,cache,output,sequence,factor,pixels,rows,index,glossy,
                   glossy?glossy_samples:flat_samples,0);
}
__device__ __forceinline__ void camera_samples(const V* scene,const float4* balls,
        const int* lut,const V* cache,V* output,const float4* sequence,int factor,
        int pixels,int rows,int index,bool glossy,int samples,unsigned phase){
    int lane_id=threadIdx.x%32;
    int x=index%pixels,y=index/pixels;
    unsigned scramble=index+0xf87bad05u+phase*0x5bd1e995u;
    float dx=random01(scramble),dy=random01(scramble);
    float du=random01(scramble),dv=random01(scramble);
    V sum=gray(0);
    for(int j=lane_id;j<samples;j+=32){
        unsigned state=unsigned(index)+unsigned(j)*0x9e3779b9u+0x36b2f1a1u+phase*0x27d4eb2du;
        float4 q=sequence[j];
        V p=make_float3((x+fract01(q.x+dx))/pixels,film_top(pixels,rows)-(y+fract01(q.y+dy))/pixels,1e-6f);
        V d=unit(sub(p,view_eye(scene,pixels,rows))),beta=gray(1),n;
        int face=glossy?diffuse_hit(p,d,scene,balls,beta,state,fract01(q.z+du),fract01(q.w+dv))
                       :intersect(p,d,scene,n);
        if(face>=0){
            V l=mul(albedo(face,p),incident(face,p,lut,factor,cache));
            l=add(l,emitted(face,p,scene));
            sum=add(sum,mul(beta,l));
        }
    }
    #pragma unroll
    for(int step=16;step;step/=2){
        sum.x+=__shfl_down_sync(0xffffffffu,sum.x,step);
        sum.y+=__shfl_down_sync(0xffffffffu,sum.y,step);
        sum.z+=__shfl_down_sync(0xffffffffu,sum.z,step);
    }
    if(!lane_id) output[index]=scale(sum,1.f/samples);
}

// One CUDA warp shares a pixel. Spend extra samples on glossy camera paths.
__device__ __forceinline__ void camera_samples(const V* scene,const float4* balls,
        const int* lut,const V* cache,V* output,const float4* sequence,int factor,
        int pixels,int index,bool glossy,int samples,unsigned phase);
// For the Cornell eye (z=-1) and room (0<=z<=1), a pixel's subrays are
// within sqrt(2)/pixels of its center ray at equal z. Pad the bounds slightly.
extern "C" __global__ void adaptive_view(const V* scene,const float4* balls,const int* lut,
        const V* cache,V* output,const float4* sequence,int factor,int pixels,
        int flat_samples,int glossy_samples){
    int index=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(index>=pixels*pixels) return;
    int x=index%pixels,y=index/pixels;
    V center=make_float3((x+.5f)/pixels,1-(y+.5f)/pixels,1e-6f);
    V ray=unit(sub(center,scene[5]));
    bool glossy=false;
    #pragma unroll
    for(int j=0;j<4;j++){
        float4 ball=balls[j];
        ball.w+=1.42f/pixels+1e-5f;
        glossy |= sphere_t(scene[5],ray,ball)<10.f;
    }
    camera_samples(scene,balls,lut,cache,output,sequence,factor,pixels,index,glossy,
                   glossy?glossy_samples:flat_samples,0);
}
__device__ __forceinline__ void camera_samples(const V* scene,const float4* balls,
        const int* lut,const V* cache,V* output,const float4* sequence,int factor,
        int pixels,int index,bool glossy,int samples,unsigned phase){
    int lane_id=threadIdx.x%32;
    int x=index%pixels,y=index/pixels;
    unsigned scramble=index+0xf87bad05u+phase*0x5bd1e995u;
    float dx=random01(scramble),dy=random01(scramble);
    float du=random01(scramble),dv=random01(scramble);
    V sum=gray(0);
    for(int j=lane_id;j<samples;j+=32){
        unsigned state=unsigned(index)+unsigned(j)*0x9e3779b9u+0x36b2f1a1u+phase*0x27d4eb2du;
        float4 q=sequence[j];
        V p=make_float3((x+fract01(q.x+dx))/pixels,1-(y+fract01(q.y+dy))/pixels,1e-6f);
        V d=unit(sub(p,scene[5])),beta=gray(1),n;
        int face=glossy?diffuse_hit(p,d,scene,balls,beta,state,fract01(q.z+du),fract01(q.w+dv))
                       :intersect(p,d,scene,n);
        if(face>=0){
            V l=mul(albedo(face,p),incident(face,p,lut,factor,cache));
            if(is_light(face,p,scene)) l=add(l,scene[4]);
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

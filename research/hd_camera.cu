// One entry per pixel that still needs rays. Warp-aggregated appends keep
// nearby pixels together. Sample streams depend on pixel ID, never queue order.
extern "C" __global__ void queue_pixels(int n,int* budget,const int* tags,
                                      int* work,int* total,int profile){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int samples=i<n?budget[i]:0;
    unsigned active=__ballot_sync(0xffffffffu,samples>0);
    if(!samples) return;
    if(profile){
        int tag=tags[i];
        if(tag<0) samples=profile==1?128:96;
        else if(tag==3) samples=profile==1?64:32;
        else if(tag>0) samples=profile==1?(samples>=96?64:32):(samples>=128?64:32);
        budget[i]=samples;
    }
    int lane=threadIdx.x%32;
    int first=__ffs(active)-1;
    int start=lane==first?atomicAdd(total,__popc(active)):0;
    start=__shfl_sync(active,start,first);
    work[start+__popc(active & ((1u<<lane)-1))]=i;
}

extern "C" __global__ void trace_queue(const V* scene,const float4* balls,const int* lut,
        const V* cache,V* output,const float4* sequence,int factor,int pixels,int rows,
        const int* tags,const int* budget,const int* phase,const int* work,const int* total){
    int threads=blockDim.x*gridDim.x;
    for(int q=(blockIdx.x*blockDim.x+threadIdx.x)/32;q<*total;q+=threads/32){
        int i=work[q],tag=tags[i];
        unsigned shift=(tag>0 && tag!=3)?unsigned(*phase):0;
        camera_samples(scene,balls,lut,cache,output,sequence,factor,pixels,rows,i,tag!=0,budget[i],shift);
    }
}

__device__ unsigned char display_channel(float x){
    x=.88f*fmaxf(0.f,x);
    float y=(x*(2.51f*x+.03f))/(x*(2.43f*x+.59f)+.14f);
    return __float2uint_rn(255.f*powf(fminf(y,1.f),1.f/2.2f));
}
extern "C" __global__ void pack_rgb(const V* image,uchar3* output,int n,int bgr){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    V c=image[i];
    unsigned char r=display_channel(c.x),g=display_channel(c.y),b=display_channel(c.z);
    output[i]=bgr?make_uchar3(b,g,r):make_uchar3(r,g,b);
}

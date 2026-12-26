// A thread block owns a 1,024-sample tile. Build its candidate queue in
// shared memory, leaving each ray at its original deterministic sample index.
extern "C" __global__ void tile_links(const V* centers,const V* normals,
    const int* faces,const int* lut,const V* scene,const float4* balls,
    const float4* samples,int* hits,uchar4* weights,int factor,int spp,int* missed,
    const unsigned* masks,const int* cells,int* size,int words
#ifdef PATCH_SCHEDULE
    ,const int* schedule,const int* phase
#endif
    ){
    __shared__ int list[1024];
    __shared__ int total;
    int t=threadIdx.x,n=cells[0];
    if(n==0) return;
    int tile=blockIdx.x;
#ifdef PATCH_SCHEDULE
    tile=schedule[phase[0]*gridDim.x+tile];
    if(tile<0) return; // Uniform block exit before the shared-memory barrier.
#endif
    if(t<32){
        int word=tile*32+t;
        unsigned bits=0;
        if(word<words){
            if(n<0) bits=0xffffffffu;
            else for(int j=1;j<=n;j++) bits|=masks[cells[j]*words+word];
        }
        int prefix=__popc(bits);
        #pragma unroll
        for(int shift=1;shift<32;shift*=2){
            int v=__shfl_up_sync(0xffffffffu,prefix,shift);
            if(t>=shift) prefix+=v;
        }
        if(t==31){
            total=prefix;
            if(prefix) atomicAdd(size,prefix);
        }
        int base=prefix-__popc(bits);
        while(bits){
            list[base++]=word*32+__ffs(bits)-1;
            bits&=bits-1;
        }
    }
    __syncthreads();
    for(int k=t;k<total;k+=blockDim.x){
        int index=list[k];
        PatchSampler patch=make_sampler(index/spp,factor,centers,normals,faces);
        V p,d;
        patch.ray(samples[index%spp],p,d);
        uchar4 w;
        int id=trace_link(p,d,index,lut,scene,balls,factor,missed,w);
        uchar4 old=weights[index];
        if(hits[index]!=id) hits[index]=id;
        if(old.x!=w.x || old.y!=w.y || old.z!=w.z) weights[index]=w;
    }
}

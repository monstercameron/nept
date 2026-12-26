// Conservative spatial index, one bit per cached sample per cell.
// Trace through stationary reflectors with moving balls removed. Any path that
// changes must meet a moving sphere before leaving this stationary prefix.
__device__ unsigned cell_mask(V p,V d,float distance,float4 area,float4 ball){
    float dx=(area.z-area.x)*.25f,dz=(area.w-area.y)*.25f;
    float radius=ball.w+.5f*sqrtf(dx*dx+dz*dz)+.0001f;
    unsigned mask=0;
    #pragma unroll
    for(int k=0;k<16;k++){
        V c=make_float3(area.x+(k%4+.5f)*dx,ball.y,area.y+(k/4+.5f)*dz);
        V v=sub(c,p);
        float u=fminf(distance,fmaxf(0.f,dot3(v,d)));
        V diff=sub(v,scale(d,u));
        if(dot3(diff,diff)<=radius*radius) mask|=1u<<k;
    }
    return mask;
}
extern "C" __global__ void index_paths(const V* centers,const V* normals,const int* faces,
    const V* scene,const float4* fixed,const float4* balls,const float4* samples,
    const float4* areas,const int* moving,unsigned* masks,int count,int factor,int spp){
    int i=blockIdx.x;
    PatchSampler patch=make_sampler(i,factor,centers,normals,faces);
    for(int j=threadIdx.x;j<spp;j+=blockDim.x){
        int index=i*spp+j;
        V p,d,beta=gray(1);
        patch.ray(samples[j],p,d);
        unsigned mask[4]={0,0,0,0},state=0x739f25abu+index;
        for(int depth=0;depth<=8;depth++){
            V start=p,n;
            int face=cast_ray(p,d,scene,fixed,n);
            float length=dot3(sub(p,start),d);
            for(int m=0;m<count;m++)
                mask[m]|=cell_mask(start,d,length,areas[m],balls[moving[m]]);
            if(face<METAL_BASE || !scatter(face-METAL_BASE,p,d,n,beta,state)) break;
        }
        for(int m=0;m<count;m++){
            for(int k=0;k<16;k++){
                unsigned word=__ballot_sync(0xffffffffu,mask[m]&(1u<<k));
                if((threadIdx.x&31)==0)
                    masks[(m*16+k)*(gridDim.x*spp/32)+index/32]=word;
            }
        }
    }
}

__device__ int cell_of(float4 ball,float4 area){
    if(ball.x<area.x || ball.z<area.y || ball.x>area.z || ball.z>area.w)
        return -1;
    int x=min(3,int(4*(ball.x-area.x)/(area.z-area.x)));
    int z=min(3,int(4*(ball.z-area.y)/(area.w-area.y)));
    return x+4*z;
}

// Rebuild everything if the index cannot conservatively cover both endpoints.
// A change to the stationary scene requires a new index before reuse.
extern "C" __global__ void affected_cells(const float4* prev,const float4* curr,
    const float4* anchor,const float4* areas,const int* moving,int count,int* cells){
    if(threadIdx.x!=0) return;
    int n=0;
    bool changed=false;
    // A temporarily still member can reflect into another moving sphere.
    // Include every indexed sphere whenever any member changes.
    for(int m=0;m<count;m++){
        int j=moving[m];
        float4 a=prev[j],b=curr[j];
        changed|=(a.x!=b.x || a.y!=b.y || a.z!=b.z || a.w!=b.w);
        if(a.y!=anchor[j].y || b.y!=anchor[j].y ||
           a.w!=anchor[j].w || b.w!=anchor[j].w){cells[0]=-1;return;}
        int old=cell_of(a,areas[m]),now=cell_of(b,areas[m]);
        if(old<0 || now<0){cells[0]=-1;return;}
        cells[++n]=16*m+old;
        if(old!=now) cells[++n]=16*m+now;
    }
    for(int j=0;j<4;j++){
        bool dynamic=false;
        for(int m=0;m<count;m++) if(moving[m]==j) dynamic=true;
        float4 a=anchor[j],b=curr[j],c=prev[j];
        if(!dynamic && (a.x!=b.x || a.y!=b.y || a.z!=b.z || a.w!=b.w ||
                        a.x!=c.x || a.y!=c.y || a.z!=c.z || a.w!=c.w)){
            cells[0]=-1;return;
        }
    }
    cells[0]=changed?n:0;
}

// One warp compacts 1024 ray bits. Each candidate appears only once.
extern "C" __global__ void candidate_list(const unsigned* masks,const int* cells,
    int* list,int* size,int words){
    int word=blockIdx.x*blockDim.x+threadIdx.x,lane=threadIdx.x&31;
    int n=cells[0];
    if(n<=0){
        if(!word) *size=n<0?32*words:0;
        return;
    }
    unsigned bits=0;
    if(word<words){
        for(int j=1;j<=n;j++) bits|=masks[cells[j]*words+word];
    }
    int prefix=__popc(bits),offset=0;
    #pragma unroll
    for(int shift=1;shift<32;shift*=2){
        int x=__shfl_up_sync(0xffffffffu,prefix,shift);
        if(lane>=shift) prefix+=x;
    }
    if(lane==31 && prefix) offset=atomicAdd(size,prefix);
    offset=__shfl_sync(0xffffffffu,offset,31)+prefix-__popc(bits);
    while(bits){
        list[offset++]=word*32+__ffs(bits)-1;
        bits&=bits-1;
    }
}

extern "C" __global__ void selective_links(const V* centers,const V* normals,
    const int* faces,const int* lut,const V* scene,const float4* balls,
    const float4* samples,int* hits,uchar4* weights,int factor,int spp,int* missed,
    const int* list,const int* size,const int* cells){
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<*size;k+=gridDim.x*blockDim.x){
        int index=cells[0]<0?k:list[k];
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

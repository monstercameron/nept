// Two-level transport tables. CELLS, MOMENTS, F2 (patches per cell) and ENTRY (short or int) come from Python.
typedef float3 V;

// Per patch: how its rays fall into each cell, weighted by every basis function.
// Integers, so the table is exact for the given ray list. Column-major by patch.
extern "C" __global__ void project_rays(const int* hits,const int* phi,ENTRY* table,float* norm,int* worst,int n,int spp){
    int t=threadIdx.x, i=blockIdx.x;
    __shared__ int bins[CELLS*MOMENTS];
    __shared__ int total;
    for(int j=t;j<CELLS*MOMENTS;j+=256) bins[j]=0;
    if(t==0) total=0;
    __syncthreads();
    int count=0;
    for(int j=t;j<spp;j+=256){
        int h=hits[size_t(i)*spp+j];
        if(h<0) continue;
        count++;
        for(int k=0;k<MOMENTS;k++) atomicAdd(&bins[h/F2*MOMENTS+k],phi[k*F2+h%F2]);
    }
    atomicAdd(&total,count);
    __syncthreads();
    int high=0;
    for(int j=t;j<CELLS*MOMENTS;j+=256){
        high=max(high,abs(bins[j]));
        table[size_t(j)*n+i]=(ENTRY)bins[j];
    }
    if(sizeof(ENTRY)==2 && high>32767) atomicMax(worst,high);
    if(t==0) norm[i]=1.f/total;
}
// Direct light: only emitting patches visit the list of patches whose rays reach them.
extern "C" __global__ void splat(const int* ptr,const int* rows,const int* source,const V* e,float* out){
    V c=e[source[blockIdx.x]];
    if(c.x==0.f && c.y==0.f && c.z==0.f) return;
    for(int m=ptr[blockIdx.x]+threadIdx.x;m<ptr[blockIdx.x+1];m+=blockDim.x){
        float* o=out+3*rows[m];
        atomicAdd(o,c.x); atomicAdd(o+1,c.y); atomicAdd(o+2,c.z);
    }
}
// Basis coefficients of rho*(direct+z), one block per cell.
extern "C" __global__ void restrict_cells(const float* direct,const float* z,const float* norm,const float* rho,
    const float* dual,float* out){
    int t=threadIdx.x, cell=blockIdx.x;
    __shared__ float s[256][3*MOMENTS];
    for(int k=0;k<3*MOMENTS;k++) s[t][k]=0;
    for(int q=t;q<F2;q+=256){
        int i=cell*F2+q;
        for(int c=0;c<3;c++){
            float v=rho[3*i+c]*(direct[3*i+c]*norm[i]+z[3*i+c]);
            for(int k=0;k<MOMENTS;k++) s[t][3*k+c]+=dual[k*F2+q]*v;
        }
    }
    __syncthreads();
    for(int stride=128;stride;stride>>=1){
        if(t<stride) for(int k=0;k<3*MOMENTS;k++) s[t][k]+=s[t+stride][k];
        __syncthreads();
    }
    if(t<3*MOMENTS) out[cell*3*MOMENTS+t]=s[0][t];
}
// w = direct + z + F(P c), x = rho*w. Blocks of cells that never see each other are not stored.
extern "C" __global__ void gather_blocks(const int* ptr,const int* seen,const ENTRY* data,const float* coef,
    const float* norm,const V* direct,const V* z,const V* rho,V* w,V* x,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int cell=i/F2, q=i%F2, end=ptr[cell+1];
    float a=0,b=0,c=0;
    for(int m=ptr[cell];m<end;m++){
        const float* f=coef+seen[m]*3*MOMENTS;
        const ENTRY* s=data+size_t(m)*MOMENTS*F2+q;
        for(int k=0;k<MOMENTS;k++){
            float v=s[k*F2];
            a+=v*f[3*k]; b+=v*f[3*k+1]; c+=v*f[3*k+2];
        }
    }
    float g=norm[i];
    V o=make_float3(g*(a+direct[i].x)+z[i].x,g*(b+direct[i].y)+z[i].y,g*(c+direct[i].z)+z[i].z);
    w[i]=o;
    x[i]=make_float3(rho[i].x*o.x,rho[i].y*o.y,rho[i].z*o.z);
}
// Trace one row in `every` with the whole ray list and store what the tables miss.
// unit=1 spreads the rows inside each cell, unit=F2 refreshes whole cells.
extern "C" __global__ void refresh(const int* hits,const float* norm,const int* phase,const V* direct,const V* rho,
    const V* x,const V* w,V* z,V* out,int spp,int every,int unit,int n){
    int t=threadIdx.x, row=blockIdx.x, i=(row/unit*every+phase[0])*unit+row%unit;
    if(i>=n) return;
    __shared__ float s[256][3];
    float a=0,b=0,c=0;
    for(int j=t;j<spp;j+=256){
        int h=hits[size_t(i)*spp+j];
        if(h>=0){a+=x[h].x; b+=x[h].y; c+=x[h].z;}
    }
    s[t][0]=a; s[t][1]=b; s[t][2]=c;
    __syncthreads();
    for(int stride=128;stride;stride>>=1){
        if(t<stride) for(int k=0;k<3;k++) s[t][k]+=s[t+stride][k];
        __syncthreads();
    }
    if(t) return;
    float g=norm[i];
    V d=make_float3(g*(s[0][0]+direct[i].x)-w[i].x,g*(s[0][1]+direct[i].y)-w[i].y,g*(s[0][2]+direct[i].z)-w[i].z);
    z[i].x+=d.x; z[i].y+=d.y; z[i].z+=d.z;
    out[i]=make_float3(x[i].x+rho[i].x*d.x,x[i].y+rho[i].y*d.y,x[i].z+rho[i].z*d.z);
}
// Q x: what the cell basis cannot represent.
extern "C" __global__ void detail(const V* x,const V* coef,const int* phi,V* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    V v=x[i];
    const V* c=coef+i/F2*MOMENTS;
    for(int k=0;k<MOMENTS;k++){
        float p=phi[k*F2+i%F2];
        v.x-=p*c[k].x; v.y-=p*c[k].y; v.z-=p*c[k].z;
    }
    out[i]=v;
}
// Two-level Monte Carlo: every row, one ray in `every`. The offset differs per row and
// steps once per frame, so `every` frames together use each ray once.
extern "C" __global__ void sample(const int* hits,const int* phase,const V* fine,const V* rho,const V* x,V* out,
    int spp,int every,int n){
    int t=threadIdx.x, i=blockIdx.x;
    unsigned u=unsigned(i)*2654435761u;
    u^=u>>16; u*=2246822519u; u^=u>>13;
    u=u%unsigned(every)+unsigned(phase[0]);
    __shared__ float s[256][4];
    float a=0,b=0,c=0,m=0;
    for(int j=t*every+int(u%unsigned(every));j<spp;j+=256*every){
        int h=hits[size_t(i)*spp+j];
        if(h>=0){a+=fine[h].x; b+=fine[h].y; c+=fine[h].z; m+=1;}
    }
    s[t][0]=a; s[t][1]=b; s[t][2]=c; s[t][3]=m;
    __syncthreads();
    for(int stride=128;stride;stride>>=1){
        if(t<stride) for(int k=0;k<4;k++) s[t][k]+=s[t+stride][k];
        __syncthreads();
    }
    if(t) return;
    float g=1.f/fmaxf(s[0][3],1.f);
    out[i]=make_float3(x[i].x+rho[i].x*g*s[0][0],x[i].y+rho[i].y*g*s[0][1],x[i].z+rho[i].z*g*s[0][2]);
}
// Detail through each patch's few strongest links, on top of the stored rest. A link packs hit count and patch: count<<18|patch.
extern "C" __global__ void strongest(const int* links,const float* norm,const V* fine,const V* rho,const V* x,
    const V* rest,V* z,V* out,int keep,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float a=0,b=0,c=0;
    for(int k=0;k<keep;k++){
        int link=links[size_t(k)*n+i];
        V v=fine[link&0x3ffff];
        float m=link>>18;
        a+=m*v.x; b+=m*v.y; c+=m*v.z;
    }
    float g=norm[i];
    z[i]=make_float3(rest[i].x+g*a,rest[i].y+g*b,rest[i].z+g*c);
    out[i]=make_float3(x[i].x+rho[i].x*g*a,x[i].y+rho[i].y*g*b,x[i].z+rho[i].z*g*c);
}

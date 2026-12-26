// Solver arithmetic around the project's gather_light kernel. Included after refine.cu.
// Scalars per channel. Directions: 0 proposal, 1 room-wide shape, 2 last move.
#ifndef PARENTS
#define PARENTS 696
#define FACTOR2 64
#endif
// accumulate() keeps per channel: 6 entries of the 3x3 matrix, 3 right hand sides, phi.
#define FIELDS 11
#define INPUTS 17
#ifndef WIDTH
#define WIDTH 24
#endif

__device__ float3 less(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}

// y = emission+x. Every solver traces this once per frame.
extern "C" __global__ void lit(const float* e,const float* x,float* y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=e[i]+x[i];
}
// r = rho*F(e+x)-x, and clear the round state.
extern "C" __global__ void begin(const float* rho,const float* gathered,const float* x,
    float* r,float* p,float* ap,float* z,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    r[i]=rho[i]*gathered[i]-x[i];
    p[i]=0; ap[i]=0; z[i]=0;
}
// Mean over the FACTOR2 patches of each parent cell for up to three fields.
extern "C" __global__ void parents(const V* a,const V* b,const V* c,V* out,int fields){
    int t=threadIdx.x, parent=blockIdx.x;
    __shared__ float s[256][9];
    float v[9]={0};
    const V* list[3]={a,b,c};
    for(int j=t;j<FACTOR2;j+=256) for(int f=0;f<fields;f++){
        V q=list[f][parent*FACTOR2+j];
        v[3*f]+=q.x; v[3*f+1]+=q.y; v[3*f+2]+=q.z;
    }
    for(int k=0;k<9;k++) s[t][k]=v[k];
    __syncthreads();
    for(int stride=128;stride;stride>>=1){
        if(t<stride) for(int k=0;k<3*fields;k++) s[t][k]+=s[t+stride][k];
        __syncthreads();
    }
    if(t==0) for(int f=0;f<fields;f++)
        out[f*PARENTS+parent]=make_float3(s[0][3*f]/FACTOR2,s[0][3*f+1]/FACTOR2,s[0][3*f+2]/FACTOR2);
}
// The shared per-patch network. `cells` holds the averaged fields per parent.
// Order: r, r_parent, r_near, r_group, r_room, p, p_parent, p_group, z, z_parent, z_group.
extern "C" __global__ void propose(const float* r,const float* p,const float* z,const float* rho,
    const float* seen,const float* cells,const float* shared,const float* unit,const float* w,
    const float* fix,float* d,int n,int round,int mode){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int patch=i/3, ch=i%3, parent=patch/FACTOR2;
    const float* q=cells+(parent*3+ch)*8;
    float f[FIELDS]={r[i],q[0],q[1],q[2],q[3],p[i],q[4],q[5],z[i],q[6],q[7]};
    float out[FIELDS];
    if(mode==0){                      // network
        float h[INPUTS], a[WIDTH], b[WIDTH], inverse=1.f/unit[ch];
        for(int k=0;k<FIELDS;k++){float v=f[k]*inverse; h[k]=v/(1.f+fabsf(v));}
        h[11]=rho[i]; h[12]=seen[i]; h[13]=shared[ch]; h[14]=shared[3+parent*3+ch];
        h[15]=round/3.f; h[16]=p[i]!=0.f;
        for(int j=0;j<WIDTH;j++){
            float v=w[WIDTH*INPUTS+j];
            for(int k=0;k<INPUTS;k++) v+=w[j*INPUTS+k]*h[k];
            a[j]=v/(1.f+expf(-v));
        }
        w+=WIDTH*(INPUTS+1);
        for(int j=0;j<WIDTH;j++){
            float v=w[WIDTH*WIDTH+j];
            for(int k=0;k<WIDTH;k++) v+=w[j*WIDTH+k]*a[k];
            b[j]=v/(1.f+expf(-v));
        }
        w+=WIDTH*(WIDTH+1);
        for(int j=0;j<FIELDS;j++){
            float v=w[FIELDS*WIDTH+j];
            for(int k=0;k<WIDTH;k++) v+=w[j*WIDTH+k]*b[k];
            out[j]=tanhf(v);
        }
    }else for(int j=0;j<FIELDS;j++) out[j]=tanhf(w[(round<3?round:3)*FIELDS+j]);
    float gain=8.f*rho[i], v=f[0]*(1.f+out[0]);
    for(int j=1;j<FIELDS;j++) v+=gain*f[j]*out[j];
    v+=fix[parent*3+ch];
    d[i]=v;
}
// d = r + coarse cell correction.
extern "C" __global__ void add_cells(const V* r,const V* fix,V* d,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) d[i]=add(r[i],fix[i/FACTOR2]);
}
// Partial sums per block of 256 patches. gd is F d, turned into A d in place.
extern "C" __global__ void accumulate(const V* rho,const V* r,const V* d,V* gd,const V* shape,
    const V* ap,float* partial,int n){
    int t=threadIdx.x, i=blockIdx.x*256+t;
    __shared__ float s[256][30];
    float v[30]={0};
    if(i<n){
        gd[i]=less(d[i],mul(rho[i],gd[i]));
        for(int c=0;c<3;c++){
            float w=1.f/fmaxf(lane(rho[i],c),1e-4f), y=lane(r[i],c);
            float q[3]={lane(gd[i],c),lane(shape[i],c),lane(ap[i],c)};
            float* o=v+10*c;
            o[0]=w*q[0]*q[0]; o[1]=w*q[0]*q[1]; o[2]=w*q[1]*q[1];
            o[3]=w*q[0]*q[2]; o[4]=w*q[1]*q[2]; o[5]=w*q[2]*q[2];
            o[6]=w*q[0]*y; o[7]=w*q[1]*y; o[8]=w*q[2]*y; o[9]=w*y*y;
        }
    }
    for(int k=0;k<30;k++) s[t][k]=v[k];
    __syncthreads();
    for(int stride=128;stride;stride>>=1){
        if(t<stride) for(int k=0;k<30;k++) s[t][k]+=s[t+stride][k];
        __syncthreads();
    }
    if(t<30) partial[blockIdx.x*30+t]=s[0][t];
}
// Sum partials in double precision and solve the 3x3 system for each channel.
extern "C" __global__ void solve3(const float* partial,float* alpha,double* value,int blocks){
    int t=threadIdx.x;
    __shared__ double g[30];
    if(t<30){
        double v=0;
        for(int b=0;b<blocks;b++) v+=partial[b*30+t];
        g[t]=v;
    }
    __syncthreads();
    if(t>=3) return;
    double* o=g+10*t;
    double a[3][3]={{o[0],o[1],o[3]},{o[1],o[2],o[4]},{o[3],o[4],o[5]}}, b[3]={o[6],o[7],o[8]}, m[3], l[3][3], y[3], x[3];
    for(int i=0;i<3;i++) m[i]=sqrt(fmax(a[i][i],1e-30));
    for(int i=0;i<3;i++){
        for(int j=0;j<=i;j++){
            double v=a[i][j]/(m[i]*m[j])+(i==j?1e-7:0);
            for(int k=0;k<j;k++) v-=l[i][k]*l[j][k];
            l[i][j]=i==j?sqrt(fmax(v,1e-12)):v/l[j][j];
        }
        double v=b[i]/m[i];
        for(int k=0;k<i;k++) v-=l[i][k]*y[k];
        y[i]=v/l[i][i];
    }
    for(int i=2;i>=0;i--){
        double v=y[i];
        for(int k=i+1;k<3;k++) v-=l[k][i]*x[k];
        x[i]=v/l[i][i];
    }
    for(int i=0;i<3;i++) alpha[3*i+t]=float(x[i]/m[i]);
    value[t]=o[9];
}
// Build the step and measure the objective it would give. x and r stay untouched.
extern "C" __global__ void advance(const float* alpha,const V* rho,const V* r,const V* d,const V* ad,
    const V* shape,const V* ashape,V* p,V* ap,float* partial,int n){
    int t=threadIdx.x, i=blockIdx.x*256+t;
    __shared__ float s[256][3];
    V a=make_float3(alpha[0],alpha[1],alpha[2]), b=make_float3(alpha[3],alpha[4],alpha[5]),
      c=make_float3(alpha[6],alpha[7],alpha[8]), w=make_float3(0,0,0);
    if(i<n){
        p[i]=add(add(mul(a,d[i]),mul(b,shape[i])),mul(c,p[i]));
        ap[i]=add(add(mul(a,ad[i]),mul(b,ashape[i])),mul(c,ap[i]));
        V next=less(r[i],ap[i]);
        w=make_float3(next.x*next.x/fmaxf(rho[i].x,1e-4f),next.y*next.y/fmaxf(rho[i].y,1e-4f),
                      next.z*next.z/fmaxf(rho[i].z,1e-4f));
    }
    s[t][0]=w.x; s[t][1]=w.y; s[t][2]=w.z;
    __syncthreads();
    for(int stride=128;stride;stride>>=1){
        if(t<stride) for(int k=0;k<3;k++) s[t][k]+=s[t+stride][k];
        __syncthreads();
    }
    if(t<3) partial[blockIdx.x*3+t]=s[0][t];
}
// Compare the measured objective with the value before the step.
extern "C" __global__ void judge(const float* partial,const double* value,float* reject,double* after,int blocks){
    int t=threadIdx.x;
    if(t>=3) return;
    double v=0;
    for(int b=0;b<blocks;b++) v+=partial[b*3+t];
    bool ok=v<=value[t];                // false for NaN and infinity too
    reject[t]=ok?0.f:1.f;
    after[t]=ok?v:value[t];
}
// Largest share of the step that keeps every patch nonnegative, times 0.995 if
// a patch would cross zero. Along the line to the minimiser the objective is a
// convex quadratic, so any share in [0,1] still lowers it.
extern "C" __global__ void boundary(const V* x,const V* p,float* partial,int n){
    int t=threadIdx.x, i=blockIdx.x*256+t;
    __shared__ float s[256][3];
    for(int c=0;c<3;c++){
        float m=1e30f;
        if(i<n){
            float a=fmaxf(0.f,lane(x[i],c)), v=lane(p[i],c);
            if(a+v<0.f) m=.995f*a/-v;
        }
        s[t][c]=m;
    }
    __syncthreads();
    for(int stride=128;stride;stride>>=1){
        if(t<stride) for(int c=0;c<3;c++) s[t][c]=fminf(s[t][c],s[t+stride][c]);
        __syncthreads();
    }
    if(t<3) partial[blockIdx.x*3+t]=s[0][t];
}
extern "C" __global__ void shorten(const float* partial,float* share,int blocks){
    int t=threadIdx.x;
    if(t>=3) return;
    float m=1.f;
    for(int b=0;b<blocks;b++) m=fminf(m,partial[b*3+t]);
    share[t]=m;
}
// Apply accepted channels. A rejected channel keeps x and r bit for bit.
extern "C" __global__ void commit(const float* reject,const float* share,float* x,float* r,float* p,float* ap,float* z,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    z[i]=r[i];
    if(reject[i%3]!=0.f){p[i]=0; ap[i]=0; return;}
    p[i]*=share[i%3]; ap[i]*=share[i%3];
    x[i]+=p[i]; r[i]-=ap[i];
}
// Shown lighting: optional free bounce x+r, then clamp. Clamping can only move
// each patch closer to the nonnegative solution.
extern "C" __global__ void finish(const float* x,const float* r,float* out,int bounce,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) out[i]=fmaxf(0.f,x[i]+bounce*r[i]);
}
// How many of each patch's rays land in each parent cell. Stored parent-major.
extern "C" __global__ void histogram(const int* hits,unsigned short* table,int n,int spp){
    int t=threadIdx.x, i=blockIdx.x;
    __shared__ int bins[PARENTS];
    for(int j=t;j<PARENTS;j+=256) bins[j]=0;
    __syncthreads();
    for(int j=t;j<spp;j+=256){
        int h=hits[i*spp+j];
        if(h>=0) atomicAdd(&bins[h/FACTOR2],1);
    }
    __syncthreads();
    for(int j=t;j<PARENTS;j+=256) table[size_t(j)*n+i]=(unsigned short)bins[j];
}
// Transport of a field that is constant per parent cell. Same rays, no ray list.
extern "C" __global__ void gather_cells(const unsigned short* table,const V* cells,V* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    V v=make_float3(0,0,0);
    float total=0;
    for(int j=0;j<PARENTS;j++){
        float c=table[size_t(j)*n+i];
        v=add(v,scale(cells[j],c)); total+=c;
    }
    out[i]=scale(v,1.f/total);
}
// Spread one value per parent cell over its patches.
extern "C" __global__ void expand(const V* cells,V* d,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) d[i]=cells[i/FACTOR2];
}

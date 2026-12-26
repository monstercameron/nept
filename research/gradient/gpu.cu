// CUDA versions of the passes in cpu.cpp. common.h, trace.h, solve.h and the
// network constants NETP are prepended by gpu.py.
#define EACH(n) for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(n);i+=gridDim.x*blockDim.x)
#define K extern "C" __global__ void

K k_gbuffer(const Scene*s,V*pos,V*nrm,V*alb,V*emit,int w,int h){
    EACH(w*h) primary(*s,i%w,i/w,w,h,pos[i],nrm[i],alb[i],emit[i]);
}
K k_sample(const Scene*s,const V*pos,const V*nrm,Tally*out,int w,int h,int first,int count,int seed,int grad){
    EACH(w*h){ Tally t=out[i]; sample_pixel(*s,pos,nrm,i%w,i/w,w,h,first,count,unsigned(seed),grad!=0,t); out[i]=t; }
}
K k_init(W*q,const float*a,const float*wx,const float*wy,int w,int h){
    EACH(w*h) q[i]=W{a[i],i%w+1<w?wx[i]:0,i/w+1<h?wy[i]:0,0};
}
K k_diag(W*q,int w,int h){ EACH(w*h) q[i].d=diag_px(q,i%w,i/w,w); }
K k_coarsen(const W*q,W*c,int w,int h,const float*mode){
    int cw=(w+1)/2,ch=(h+1)/2;
    EACH(cw*ch) c[i]=coarsen_px(q,i%cw,i/cw,w,h,mode[0],mode[1]);
}
K k_gradient(const V*x,const V*p,const V*gx,const V*gy,const W*q,V*g,int w,int h){
    EACH(w*h) g[i]=gradient_px(x,p,gx,gy,q,i%w,i/w,w,h);
}
K k_restrict(const V*g,V*c,int w,int h){
    int cw=(w+1)/2,ch=(h+1)/2;
    EACH(cw*ch) c[i]=restrict_px(g,i%cw,i/cw,w,h);
}
K k_restrict_residual(const V*g,const V*e,const W*q,V*c,int w,int h){
    int cw=(w+1)/2,ch=(h+1)/2;
    EACH(cw*ch) c[i]=restrict_residual_px(g,e,q,i%cw,i/cw,w,h);
}
K k_half(V*e,const W*q,const V*g,const V*up,int w,int h,int color,int coarse,int fresh){
    int m=(w+1)/2;
    EACH(m*h){
        int y=i/m,x=2*(i%m)+((y+color)&1);
        if(x>=w) continue;
        V s{0,0,0};
        if(coarse) s=up_nbr(up,q,x,y,w,h);
        if(!fresh) s=s+nbr(e,q,x,y,w,h);
        e[y*w+x]=(s-g[y*w+x])*q[y*w+x].d;
    }
}
K k_coarse(V*e,const W*q,const V*g,int w,int h,int sweeps,int symmetric){  // one block
    for(int k=0;k<sweeps*(1+symmetric);k++) for(int half=0;half<2;half++){
        int color=k<sweeps?half:1-half; bool fresh=k==0&&half==0;
        for(int i=threadIdx.x;i<w*h;i+=blockDim.x){
            int x=i%w,y=i/w;
            if(((x+y)&1)!=color) continue;
            V s{0,0,0}; if(!fresh) s=nbr(e,q,x,y,w,h);
            e[i]=(s-g[i])*q[i].d;
        }
        __syncthreads();
    }
}
K k_jacobi(V*e,const W*q,const V*g,int n){ EACH(n) e[i]=g[i]*-q[i].d; }
K k_z(V*z,const V*e,const W*q,const V*g,const V*up,int w,int h,int pre){
    EACH(w*h){
        int x=i%w,y=i/w;
        V s=up_nbr(up,q,x,y,w,h),c=coarse_at(up,x,y,w);
        if(pre){ s=s+nbr(e,q,x,y,w,h); c=c+e[i]; }
        z[i]=(s-g[i])*q[i].d-c;
    }
}
K k_net(V*e,const V*z,const W*q,const V*up,const V*s,const V*zold,int w,int h,int fine,int old,int pre){
    EACH(w*h){
        int x=i%w,y=i/w;
        V u=coarse_at(up,x,y,w),m=nbr(z,q,x,y,w,h)*q[i].d;
        Hist o{{0,0,0},{0,0,0}}; if(old) o=Hist{s[i],zold[i]};
        float f[NF],k[NO];
        features(q,x,y,w,z[i],m,u,o,fine!=0,f); net(NETP,f,k);
        V r=u*k[0]+z[i]*k[1]+m*k[2]+o.s*k[3];
        e[i]=pre?e[i]+r:r;
    }
}
// Partial sums stay on the GPU: 256 values per dot product, one block each.
K k_dots(const V*d,const W*q,const V*g,const V*As,V*Ad,float*part,int w,int h){
    __shared__ float acc[3][256];
    float a=0,b=0,c=0;
    EACH(w*h){ V v=apply_px(d,q,i%w,i/w,w,h); Ad[i]=v; a+=dot(g[i],d[i]); b+=dot(d[i],v); c+=dot(d[i],As[i]); }
    int t=threadIdx.x; acc[0][t]=a; acc[1][t]=b; acc[2][t]=c;
    __syncthreads();
    for(int s=128;s;s>>=1){ if(t<s) for(int j=0;j<3;j++) acc[j][t]+=acc[j][t+s]; __syncthreads(); }
    if(t<3) part[3*blockIdx.x+t]=acc[t][0];
}
K k_control(const float*part,int blocks,double*ctl,int momentum){          // one thread
    if(threadIdx.x) return;
    double v[3]={0,0,0};
    for(int i=0;i<blocks;i++) for(int j=0;j<3;j++) v[j]+=part[3*i+j];
    double sAs=ctl[2],beta=momentum&&sAs>0?-v[2]/sAs:0,den=v[1]+beta*v[2];
    double alpha=den>0?-v[0]/den:0;
    if(!(den>0)){ alpha=0; beta=0; }
    ctl[0]=alpha; ctl[1]=alpha*beta; ctl[2]=alpha*alpha*den; ctl[3]=v[0];
}
K k_step(V*x,V*g,V*s,V*As,const V*d,const V*Ad,V*zold,const W*q,const double*ctl,int n,int keep){
    float a=ctl[0],b=ctl[1];
    EACH(n){
        if(keep) zold[i]=g[i]*q[i].d;
        V m=d[i]*a+s[i]*b,r=Ad[i]*a+As[i]*b;
        s[i]=m; As[i]=r; x[i]=x[i]+m; g[i]=g[i]+r;
    }
}

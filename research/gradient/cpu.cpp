// CPU build of the tracer and solvers, exported through a C interface.
#include <chrono>
#include <vector>
#include <cstring>
#include "trace.h"
#include "solve.h"
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
#include <omp.h>
static int threads=1;
template<class F> static void rows(int w,int h,F f){
    #pragma omp parallel for num_threads(threads) schedule(static) if(w*h>=16384)
    for(int y=0;y<h;y++) f(y);
}
template<class F> static double sum_rows(int w,int h,F f){
    double s=0;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:s) if(w*h>=16384)
    for(int y=0;y<h;y++) s+=f(y);
    return s;
}
API int scene_bytes(){ return sizeof(Scene); }
API int net_size(){ return NET_SIZE; }
API void set_threads(int n){ threads=n; }

API void gbuffer(const Scene*s,int w,int h,V*pos,V*nrm,V*alb,V*emit){
    rows(w,h,[&](int y){ for(int x=0;x<w;x++){ int i=y*w+x; primary(*s,x,y,w,h,pos[i],nrm[i],alb[i],emit[i]); } });
}
API void sample(const Scene*s,int w,int h,const V*pos,const V*nrm,int first,int count,unsigned seed,int grad,Tally*out){
    #pragma omp parallel for num_threads(threads) schedule(dynamic,1)
    for(int y=0;y<h;y++) for(int x=0;x<w;x++)
        sample_pixel(*s,pos,nrm,x,y,w,h,first,count,seed,grad!=0,out[y*w+x]);
}

struct Level { int w,h; std::vector<W> q; std::vector<V> g,e,z; };
// method: 0 Jacobi, 1 red-black multigrid, 2 learned (net or constants)
struct Config { int method,pre,post,coarse,min_size,history,momentum; float mix,scale; };
struct Solver {
    int w,h,n; Config c; std::vector<Level> L; const float*net_p;
    std::vector<V> x,s,As,q,zold;
};
static void build(Solver&S,const float*a,const float*wx,const float*wy){
    Level&f=S.L[0]; int w=S.w;
    rows(w,S.h,[&](int y){ for(int x=0;x<w;x++){ int i=y*w+x; f.q[i]=W{a[i],x+1<w?wx[i]:0,y+1<S.h?wy[i]:0,0}; } });
    for(size_t l=0;l<S.L.size();l++){
        Level&v=S.L[l];
        if(l){ Level&u=S.L[l-1];
            rows(v.w,v.h,[&](int y){ for(int x=0;x<v.w;x++) v.q[y*v.w+x]=coarsen_px(u.q.data(),x,y,u.w,u.h,S.c.mix,S.c.scale); }); }
        rows(v.w,v.h,[&](int y){ for(int x=0;x<v.w;x++) v.q[y*v.w+x].d=diag_px(v.q.data(),x,y,v.w); });
    }
}
static void half_sweep(Level&v,int color,const V*coarse,bool fresh){
    rows(v.w,v.h,[&](int y){
        for(int x=(y+color)&1;x<v.w;x+=2){
            int i=y*v.w+x; V s{0,0,0};
            if(coarse) s=up_nbr(coarse,v.q.data(),x,y,v.w,v.h);
            if(!fresh) s=s+nbr(v.e.data(),v.q.data(),x,y,v.w,v.h);
            v.e[i]=(s-v.g[i])*v.q[i].d;
        }
    });
}
static void cycle(Solver&S,bool first){
    const Config&c=S.c; int n=int(S.L.size());
    if(c.method==0){ Level&v=S.L[0];
        rows(v.w,v.h,[&](int y){ for(int i=y*v.w;i<(y+1)*v.w;i++) v.e[i]=v.g[i]*-v.q[i].d; }); return; }
    for(int l=0;l+1<n;l++){
        Level&v=S.L[l],&u=S.L[l+1];
        if(c.pre){
            for(int k=0;k<c.pre;k++){ half_sweep(v,0,nullptr,k==0); half_sweep(v,1,nullptr,false); }
            rows(u.w,u.h,[&](int y){ for(int x=0;x<u.w;x++)
                u.g[y*u.w+x]=restrict_residual_px(v.g.data(),v.e.data(),v.q.data(),x,y,v.w,v.h); });
        }else rows(u.w,u.h,[&](int y){ for(int x=0;x<u.w;x++) u.g[y*u.w+x]=restrict_px(v.g.data(),x,y,v.w,v.h); });
    }
    auto mix=[&](Level&v,const V*up,bool fine){          // the learned smoother's output pass
        int w=v.w,h=v.h; bool old=fine&&c.history&&!first;
        rows(w,h,[&](int y){ for(int x=0;x<w;x++){ int i=y*w+x;
            V u=up?coarse_at(up,x,y,w):V{0,0,0},z=v.z[i],m=nbr(v.z.data(),v.q.data(),x,y,w,h)*v.q[i].d;
            Hist o{{0,0,0},{0,0,0}}; if(old) o=Hist{S.s[i],S.zold[i]};
            float f[NF],k[NO];
            features(v.q.data(),x,y,w,z,m,u,o,fine,f); net(S.net_p,f,k);
            V r=u*k[0]+z*k[1]+m*k[2]+o.s*k[3];
            v.e[i]=c.pre?v.e[i]+r:r;
        } });
    };
    if(c.method==2&&n==1){                               // single level: local information only
        Level&v=S.L[0];
        rows(v.w,v.h,[&](int y){ for(int i=y*v.w;i<(y+1)*v.w;i++) v.z[i]=v.g[i]*-v.q[i].d; });
        mix(v,nullptr,true); return;
    }
    Level&b=S.L[n-1];
    for(int k=0;k<c.coarse;k++){ half_sweep(b,0,nullptr,k==0); half_sweep(b,1,nullptr,false); }
    if(c.pre) for(int k=0;k<c.coarse;k++){ half_sweep(b,1,nullptr,false); half_sweep(b,0,nullptr,false); }
    for(int l=n-2;l>=0;l--){
        Level&v=S.L[l]; const V*up=S.L[l+1].e.data();
        int w=v.w,h=v.h;
        if(c.method==1){
            // The first half sweep reads the coarse correction directly, so no
            // separate interpolation pass is needed. After pre-smoothing the
            // colour order is reversed, which keeps the cycle symmetric.
            int k0=c.pre?1:0;
            for(int k=0;k<c.post;k++){ half_sweep(v,k0,k?nullptr:up,!c.pre&&k==0); half_sweep(v,1-k0,nullptr,false); }
        }else{
            rows(w,h,[&](int y){ for(int x=0;x<w;x++){ int i=y*w+x;
                V s=up_nbr(up,v.q.data(),x,y,w,h),c0=coarse_at(up,x,y,w);
                if(c.pre){ s=s+nbr(v.e.data(),v.q.data(),x,y,w,h); c0=c0+v.e[i]; }
                v.z[i]=(s-v.g[i])*v.q[i].d-c0; } });
            mix(v,up,l==0);
        }
    }
}
static double energy(int w,int h,const V*x,const V*p,const V*gx,const V*gy,const W*q){
    return .5*sum_rows(w,h,[&](int y){ double s=0; for(int k=0;k<w;k++){ int i=y*w+k; V d=x[i]-p[i];
        s+=double(q[i].a)*dot(d,d);
        if(k+1<w){ d=x[i+1]-x[i]-gx[i]; s+=double(q[i].x)*dot(d,d); }
        if(y+1<h){ d=x[i+w]-x[i]-gy[i]; s+=double(q[i].y)*dot(d,d); } } return s; });
}
// Runs `iters` guarded steps from x (in place). Records x and the exact energy
// after each step when asked; leave both null for timing. Returns milliseconds.
API double solve(int w,int h,const V*p,const V*gx,const V*gy,const float*a,const float*wx,const float*wy,
                 V*x,int iters,const Config*c,const float*net_p,V*trail,double*energies,double*setup_ms){
    Solver S; S.w=w; S.h=h; S.n=w*h; S.c=*c; S.net_p=net_p;
    int cw=w,ch=h; S.L.push_back({cw,ch});
    while(c->method&&cw*ch>c->min_size&&cw>2&&ch>2){ cw=(cw+1)/2; ch=(ch+1)/2; S.L.push_back({cw,ch}); }
    for(auto&v:S.L){ int n=v.w*v.h; v.q.resize(n); v.g.resize(n); v.e.resize(n); v.z.resize(n); }
    S.s.assign(S.n,V{0,0,0}); S.As=S.s; S.q=S.s; S.zold=S.s;
    auto now=[]{ return std::chrono::steady_clock::now(); };
    auto ms=[](auto d){ return std::chrono::duration<double,std::milli>(d).count(); };
    auto t0=now();
    build(S,a,wx,wy);
    Level&f=S.L[0]; const W*q=f.q.data(); V*g=f.g.data();
    rows(w,h,[&](int y){ for(int k=0;k<w;k++) g[y*w+k]=gradient_px(x,p,gx,gy,q,k,y,w,h); });
    if(setup_ms) *setup_ms=ms(now()-t0);
    double sAs=0; double spent=0;
    if(energies) energies[0]=energy(w,h,x,p,gx,gy,q);
    for(int it=0;it<iters;it++){
        cycle(S,it==0);
        const V*d=f.e.data(); V*Ad=S.q.data(),*s=S.s.data(),*As=S.As.data();
        double gd=0,dq=0,ds=0;
        #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:gd,dq,ds)
        for(int y=0;y<h;y++) for(int k=0;k<w;k++){ int i=y*w+k;
            Ad[i]=apply_px(d,q,k,y,w,h); gd+=dot(g[i],d[i]); dq+=dot(d[i],Ad[i]); ds+=dot(d[i],As[i]); }
        double beta=c->momentum&&sAs>0?-ds/sAs:0,den=dq+beta*ds;
        double alpha=den>0?-gd/den:0;               // exact minimum over span{d, previous move}
        if(!(den>0)||!(alpha==alpha)){ alpha=0; beta=0; }
        float A=float(alpha),B=float(alpha*beta);
        bool keep=c->method==2&&c->history;
        rows(w,h,[&](int y){ for(int i=y*w;i<(y+1)*w;i++){
            if(keep) S.zold[i]=g[i]*q[i].d;
            s[i]=d[i]*A+s[i]*B; As[i]=Ad[i]*A+As[i]*B; x[i]=x[i]+s[i]; g[i]=g[i]+As[i]; } });
        sAs=alpha*alpha*den;
        if(trail||energies){ auto t1=now();
            if(trail) memcpy(trail+size_t(it)*S.n,x,sizeof(V)*S.n);
            if(energies) energies[it+1]=energy(w,h,x,p,gx,gy,q);
            spent+=ms(now()-t1); }
    }
    return ms(now()-t0)-spent;
}
// 1/2 (x-y)' A (x-y): exact energy gap of x when y is the minimizer.
API double gap(int w,int h,const V*x,const V*y,const float*a,const float*wx,const float*wy){
    std::vector<V> d(w*h); for(int i=0;i<w*h;i++) d[i]=x[i]-y[i];
    double s=0;
    for(int j=0;j<h;j++) for(int k=0;k<w;k++){ int i=j*w+k; s+=double(a[i])*dot(d[i],d[i]);
        if(k+1<w){ V e=d[i+1]-d[i]; s+=double(wx[i])*dot(e,e); }
        if(j+1<h){ V e=d[i+w]-d[i]; s+=double(wy[i])*dot(e,e); } }
    return .5*s;
}

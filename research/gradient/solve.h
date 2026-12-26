// Per-pixel steps for the weighted screened Poisson problem
//   E(x) = 1/2 sum a|x-P|^2 + 1/2 sum wx|dx x-Gx|^2 + 1/2 sum wy|dy x-Gy|^2
// g is the energy gradient Ax-b. Every coarse level has the same five-point
// form, so one smoother (hand-written or learned) serves all levels.
#pragma once
#include "common.h"

struct W { float a,x,y,d; };     // data weight, edge to x+1, edge to y+1, 1/diagonal

HD V nbr(const V*v,const W*q,int x,int y,int w,int h){   // sum of w_ij v_j
    int i=y*w+x; V s{0,0,0};
    if(x+1<w) s=s+v[i+1]*q[i].x;
    if(x)     s=s+v[i-1]*q[i-1].x;
    if(y+1<h) s=s+v[i+w]*q[i].y;
    if(y)     s=s+v[i-w]*q[i-w].y;
    return s;
}
HD V up_nbr(const V*c,const W*q,int x,int y,int w,int h){ // same, v prolonged from the coarse grid
    int i=y*w+x,cw=(w+1)/2; V s{0,0,0};
    const V*r=c+(y/2)*cw;
    if(x+1<w) s=s+r[(x+1)/2]*q[i].x;
    if(x)     s=s+r[(x-1)/2]*q[i-1].x;
    if(y+1<h) s=s+c[((y+1)/2)*cw+x/2]*q[i].y;
    if(y)     s=s+c[((y-1)/2)*cw+x/2]*q[i-w].y;
    return s;
}
HD V coarse_at(const V*c,int x,int y,int w){ return c[(y/2)*((w+1)/2)+x/2]; }
HD V apply_px(const V*v,const W*q,int x,int y,int w,int h){
    int i=y*w+x; return v[i]*(1/q[i].d)-nbr(v,q,x,y,w,h);
}
HD V gradient_px(const V*u,const V*p,const V*gx,const V*gy,const W*q,int x,int y,int w,int h){
    int i=y*w+x;
    V g=(u[i]-p[i])*q[i].a;
    if(x+1<w) g=g-(u[i+1]-u[i]-gx[i])*q[i].x;
    if(x)     g=g+(u[i]-u[i-1]-gx[i-1])*q[i-1].x;
    if(y+1<h) g=g-(u[i+w]-u[i]-gy[i])*q[i].y;
    if(y)     g=g+(u[i]-u[i-w]-gy[i-w])*q[i-w].y;
    return g;
}
HD float diag_px(const W*q,int x,int y,int w){
    int i=y*w+x;
    return 1/(q[i].a+q[i].x+q[i].y+(x?q[i-1].x:0)+(y?q[i-w].y:0));
}
// Series conductance between two coarse cell centres through one fine row.
HD float series(float l,float m,float r){
    if(m<=0) return 0;
    float s=1/m; if(l>0) s+=.5f/l; if(r>0) s+=.5f/r;
    return 1/s;
}
HD W coarsen_px(const W*q,int X,int Y,int w,int h,float mix,float scale){
    W c{0,0,0,0};
    for(int k=0;k<2;k++) for(int j=0;j<2;j++) if(2*X+j<w&&2*Y+k<h) c.a+=q[(2*Y+k)*w+2*X+j].a;
    int x=2*X+1,y=2*Y+1;
    for(int k=0;k<2;k++){
        int yy=2*Y+k,xx=2*X+k;
        if(x+1<w&&yy<h){ const W*r=q+yy*w+x; c.x+=mix*series(r[-1].x,r[0].x,r[1].x)+(1-mix)*scale*r[0].x; }
        if(y+1<h&&xx<w){ const W*r=q+y*w+xx; c.y+=mix*series(r[-w].y,r[0].y,r[w].y)+(1-mix)*scale*r[0].y; }
    }
    return c;
}
HD V restrict_px(const V*g,int X,int Y,int w,int h){
    V s{0,0,0};
    for(int k=0;k<2;k++) for(int j=0;j<2;j++) if(2*X+j<w&&2*Y+k<h) s=s+g[(2*Y+k)*w+2*X+j];
    return s;
}

HD V restrict_residual_px(const V*g,const V*e,const W*q,int X,int Y,int w,int h){
    V s{0,0,0};
    for(int k=0;k<2;k++) for(int j=0;j<2;j++){ int x=2*X+j,y=2*Y+k; if(x<w&&y<h) s=s+g[y*w+x]+apply_px(e,q,x,y,w,h); }
    return s;
}

// ---- learned smoother -------------------------------------------------------
#define NF 15
#define NH 16
#define NO 4
#define NET_SIZE (NF*NH+NH + NH*NH+NH + NH*NO+NO + 2*NO)
struct Hist { V s,z; };        // previous move and previous scaled gradient
HD float cosr(float ab,float aa,float bb){ return ab/sqrtf(aa*bb+1e-30f); }
HD float part(float a,float b){ return a/(a+b+1e-15f); }
HD void features(const W*q,int x,int y,int w,V z,V nz,V u,Hist o,bool fine,float*f){
    int i=y*w+x; W c=q[i];
    float zz=dot(z,z),nn=dot(nz,nz),uu=dot(u,u),ss=dot(o.s,o.s),pp=dot(o.z,o.z);
    float lz=sqrtf(zz);
    f[0]=c.a*c.d; f[1]=sqrtf(sqrtf(f[0]));
    f[2]=(x?q[i-1].x:0)*c.d; f[3]=c.x*c.d; f[4]=(y?q[i-w].y:0)*c.d; f[5]=c.y*c.d;
    f[6]=cosr(dot(z,nz),zz,nn); f[7]=part(lz,sqrtf(nn));
    f[8]=cosr(dot(z,u),zz,uu);  f[9]=part(lz,sqrtf(uu));
    f[10]=fine;
    f[11]=cosr(dot(z,o.s),zz,ss); f[12]=part(sqrtf(ss),lz);
    f[13]=cosr(dot(z,o.z),zz,pp); f[14]=part(sqrtf(pp),lz);
}
HD float act(float v){ return v>0?v:.1f*v; }
HD void net(const float*p,const float*f,float*c){
    float a[NH],b[NH];
    for(int j=0;j<NH;j++){ float s=p[NF*NH+j]; for(int k=0;k<NF;k++) s+=p[j*NF+k]*f[k]; a[j]=act(s); }
    p+=NF*NH+NH;
    for(int j=0;j<NH;j++){ float s=p[NH*NH+j]; for(int k=0;k<NH;k++) s+=p[j*NH+k]*a[k]; b[j]=act(s); }
    p+=NH*NH+NH;
    const float*base=p+NH*NO+NO,*range=base+NO;
    for(int j=0;j<NO;j++){
        float s=p[NH*NO+j]; for(int k=0;k<NH;k++) s+=p[j*NH+k]*b[k];
        c[j]=base[j]+range[j]*s/(1+fabsf(s));
    }
}

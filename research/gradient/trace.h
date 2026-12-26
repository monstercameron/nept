// Diffuse path tracer shared by the CPU build and the CUDA kernels.
//
// Returns *lighting*: outgoing radiance divided by the albedo at the primary
// hit. A path is a deterministic function of (surface point, random key), so
// evaluating two pixels with one key gives a correlated finite difference.
#pragma once
#include "common.h"

struct Box   { float lo[3], hi[3], rgb[3], check; };
struct Ball  { float c[3], r, rgb[3], check; };
struct Lamp  { float x, z, sx, sz, rgb[3], pad; };   // on the ceiling, facing down
struct Scene {
    int nbox, nball, nlamp, depth;
    float wall[6][3], check[6];
    float eye[3], right[3], up[3], fwd[3];
    Lamp lamp[2];
    Box box[16];
    Ball ball[4];
};

HD unsigned hash(unsigned v){
    v=v*747796405u+2891336453u;
    v=((v>>((v>>28)+4u))^v)*277803737u;
    return (v>>22)^v;
}
HD unsigned path_key(int pixel,int sample,unsigned seed){
    return hash(hash(hash(seed)+unsigned(sample))+unsigned(pixel));
}
HD float rnd(unsigned key,int dim){ return (hash(key+unsigned(dim)*0x9e3779b9u)>>8)*(1.f/16777216.f); }

HD V checker(V c,float freq,V p){
    if(freq<=0) return c;
    int k=int(floorf(p.x*freq+1e-3f))+int(floorf(p.y*freq+1e-3f))+int(floorf(p.z*freq+1e-3f));
    return k&1?c*.45f:c;
}
HD bool hit_box(const Box&b,V p,V inv,float tmax,float&t,int&axis){
    float x0=(b.lo[0]-p.x)*inv.x,x1=(b.hi[0]-p.x)*inv.x;
    float y0=(b.lo[1]-p.y)*inv.y,y1=(b.hi[1]-p.y)*inv.y;
    float z0=(b.lo[2]-p.z)*inv.z,z1=(b.hi[2]-p.z)*inv.z;
    float nx=minf(x0,x1),ny=minf(y0,y1),nz=minf(z0,z1);
    float near=maxf(nx,maxf(ny,nz));
    float far=minf(maxf(x0,x1),minf(maxf(y0,y1),maxf(z0,z1)));
    if(!(near>1e-5f && near<far && near<tmax)) return false;
    t=near; axis=nx>=ny&&nx>=nz?0:ny>=nz?1:2;
    return true;
}
HD bool hit_ball(const Ball&b,V p,V d,float tmax,float&t){
    V v=V{b.c[0],b.c[1],b.c[2]}-p;
    float h=dot(v,d),q=h*h-dot(v,v)+b.r*b.r;
    if(q<=0||h<=0) return false;
    float s=h-sqrtf(q);
    if(!(s>1e-5f&&s<tmax)) return false;
    t=s; return true;
}
HD V inverse(V d){
    d.x=fabsf(d.x)<1e-9f?1e-9f:d.x; d.y=fabsf(d.y)<1e-9f?1e-9f:d.y; d.z=fabsf(d.z)<1e-9f?1e-9f:d.z;
    return V{1/d.x,1/d.y,1/d.z};
}
// Closest hit. The room is convex and closed, so every ray hits something.
HD void closest(const Scene&s,V&p,V d,V&n,V&rgb,int&wall){
    V inv=inverse(d);
    float tx=((inv.x>0)-p.x)*inv.x,ty=((inv.y>0)-p.y)*inv.y,tz=((inv.z>0)-p.z)*inv.z;
    float t=minf(tx,minf(ty,tz)),u;
    int axis=t==tx?0:t==ty?1:2,id=-1,a;
    for(int i=0;i<s.nbox;i++) if(hit_box(s.box[i],p,inv,t,u,a)){ t=u; id=i; axis=a; }
    for(int i=0;i<s.nball;i++) if(hit_ball(s.ball[i],p,d,t,u)){ t=u; id=100+i; }
    p=p+d*t; wall=-1;
    if(id>=100){
        const Ball&b=s.ball[id-100];
        n=unit(p-V{b.c[0],b.c[1],b.c[2]});
        rgb=checker(V{b.rgb[0],b.rgb[1],b.rgb[2]},b.check,p);
    }else{
        float side=axis==0?d.x:axis==1?d.y:d.z;
        float m=side>0?-1.f:1.f;
        n=V{axis==0?m:0.f,axis==1?m:0.f,axis==2?m:0.f};
        if(id>=0) rgb=checker(V{s.box[id].rgb[0],s.box[id].rgb[1],s.box[id].rgb[2]},s.box[id].check,p);
        else{
            wall=2*axis+(side>0);
            rgb=checker(V{s.wall[wall][0],s.wall[wall][1],s.wall[wall][2]},s.check[wall],p);
        }
    }
    p=p+n*2e-5f;
}
HD bool blocked(const Scene&s,V p,V d,float tmax){
    V inv=inverse(d); float t; int a;
    for(int i=0;i<s.nbox;i++) if(hit_box(s.box[i],p,inv,tmax,t,a)) return true;
    for(int i=0;i<s.nball;i++) if(hit_ball(s.ball[i],p,d,tmax,t)) return true;
    return false;
}
HD V direct(const Scene&s,V p,V n,float u0,float u1,float u2){
    int k=s.nlamp>1&&u2>=.5f;
    const Lamp&l=s.lamp[k];
    V v=V{l.x+u0*l.sx,1.f,l.z+u1*l.sz}-p;
    float r2=dot(v,v)+1e-12f,r=sqrtf(r2);
    V d=v*(1/r);
    float c=dot(n,d);
    if(c<=0||d.y<=0) return V{0,0,0};
    if(blocked(s,p,d,r-1e-4f)) return V{0,0,0};
    return V{l.rgb[0],l.rgb[1],l.rgb[2]}*(c*d.y*l.sx*l.sz*s.nlamp/(3.14159265f*r2));
}
HD V cosine(V n,float u,float v){
    float sg=n.z>=0?1.f:-1.f,a=-1/(sg+n.z),b=n.x*n.y*a;   // Duff et al. 2017
    V t{1+sg*n.x*n.x*a,sg*b,-sg*n.x},w{b,sg+n.y*n.y*a,-n.y};
    float r=sqrtf(u),phi=6.2831853f*v;
    return unit(t*(r*cosf(phi))+w*(r*sinf(phi))+n*sqrtf(maxf(0,1-u)));
}
// One lighting sample. Fixed depth, no roulette: replay needs aligned dimensions.
HD V lighting(const Scene&s,V p,V n,unsigned key){
    V sum{0,0,0},beta{1,1,1},rgb;
    int wall;
    for(int b=0;b<s.depth;b++){
        sum=sum+beta*direct(s,p,n,rnd(key,5*b),rnd(key,5*b+1),rnd(key,5*b+2));
        if(b+1==s.depth) break;
        V d=cosine(n,rnd(key,5*b+3),rnd(key,5*b+4));
        closest(s,p,d,n,rgb,wall);
        beta=beta*rgb;
    }
    return sum;
}
HD void primary(const Scene&s,int x,int y,int w,int h,V&p,V&n,V&rgb,V&emit){
    float a=(2*(x+.5f)-w)/h,b=(h-2*(y+.5f))/h;
    p=V{s.eye[0],s.eye[1],s.eye[2]};
    V d=unit(V{s.right[0],s.right[1],s.right[2]}*a+V{s.up[0],s.up[1],s.up[2]}*b+V{s.fwd[0],s.fwd[1],s.fwd[2]});
    int wall;
    closest(s,p,d,n,rgb,wall);
    emit=V{0,0,0};
    if(wall==3) for(int k=0;k<s.nlamp;k++){
        const Lamp&l=s.lamp[k];
        if(p.x>=l.x&&p.x<l.x+l.sx&&p.z>=l.z&&p.z<l.z+l.sz){ emit=V{l.rgb[0],l.rgb[1],l.rgb[2]}; rgb=V{0,0,0}; }
    }
}
// Sums for one pixel: base samples, plus offset-minus-base in +x,-x,+y,-y.
struct Tally { V f; float f2; V d[4]; float d2[4]; };
HD void sample_pixel(const Scene&s,const V*pos,const V*nrm,int x,int y,int w,int h,
                     int first,int count,unsigned seed,bool gradients,Tally&t){
    int i=y*w+x,step[4]={1,-1,w,-w};
    bool ok[4]={x+1<w,x>0,y+1<h,y>0};
    for(int k=first;k<first+count;k++){
        unsigned key=path_key(i,k,seed);
        V f=lighting(s,pos[i],nrm[i],key);
        t.f=t.f+f; t.f2+=dot(f,f);
        if(gradients) for(int j=0;j<4;j++) if(ok[j]){
            V d=lighting(s,pos[i+step[j]],nrm[i+step[j]],key)-f;
            t.d[j]=t.d[j]+d; t.d2[j]+=dot(d,d);
        }
    }
}

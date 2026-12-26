// Departure bay. The four analytic reflectors are oblate hulls and a canopy.
// Stored radii enclose the full shape for the conservative path index.
__device__ V axis_scale(int id){
    return id==0?make_float3(1.f,4.2f,1.42f):id==1?make_float3(1,3.5f,1.22f):
           id==2?make_float3(1,2.15f,1.35f):make_float3(1,2.7f,1.15f);
}
__device__ float metal_roughness(int id){
    return id==0?.095f:id==1?.19f:id==2?0.f:.045f;
}
__device__ int hull_panel(V n){
    float a=fabsf(n.y);
    float az=atan2f(n.z,n.x)*2.546479f;
    if(a<.46f) return line_dist(az)<.06f?1:2;
    if(a<.57f || (a>.89f && a<.909f)) return 3;
    if(line_dist(az)<.014f && a<.97f) return 4;
    return n.y<0?5:0;
}
__device__ V hull_color(int id,V n){
    if(id==2) return make_float3(.11f,.32f,.46f);
    V color=id==0?make_float3(.94f,.77f,.58f):id==1?make_float3(.45f,.67f,.81f):
            make_float3(.95f,.32f,.085f);
    int panel=hull_panel(n);
    if(panel==1) return gray(.3f);
    if(panel==2) return make_float3(.03f,.065f,.10f);
    if(panel==3) return make_float3(.9f,.19f,.028f);
    if(panel==4) return gray(.065f);
    return n.y<0?scale(color,.45f):color;
}
__device__ float noise_cell(int x,int y){
    unsigned state=unsigned(x)*0x5bd1e995u+unsigned(y)*0x9e3779b9u;
    return random01(state);
}
__device__ float cloud(float x,float y){
    int i=int(floorf(x)),j=int(floorf(y));
    float u=x-i,v=y-j;
    u=u*u*(3-2*u);v=v*v*(3-2*v);
    return (1-v)*((1-u)*noise_cell(i,j)+u*noise_cell(i+1,j))+
               v*((1-u)*noise_cell(i,j+1)+u*noise_cell(i+1,j+1));
}
__device__ V vista(float x,float y){
    float u=x-.405f,v=y-.485f;
    float r=sqrtf(u*u+v*v), edge=r-.347f;
    V sky=make_float3(.002f,.005f,.021f);
    float m=cloud(4*x,6*y);
    sky=add(sky,scale(make_float3(.085f,.032f,.145f),m*m));
    int sx=int(x*142),sy=int(y*142);
    float star=noise_cell(sx,sy);
    if(star>.956f && line_dist(x*142-.5f)+line_dist(y*142-.5f)<.19f)
        sky=add(sky,gray(.16f+1.6f*(star-.956f)*20));
    V rim=make_float3(.065f,.63f,1.8f);
    if(edge>0) return add(sky,scale(rim,.78f*__expf(-edge*77)));
    float z=sqrtf(fmaxf(0,1-r*r/(.347f*.347f)));
    float lx=u/.347f,ly=v/.347f;
    float sun=fmaxf(0.f,-.69f*lx+.74f*ly+.09f*z);
    float s=x+z*.16f,t=y+.09f*sinf(x*11+z*.35f);
    float band=.45f*cloud(11*s,28*t)+.28f*cloud(28*s,57*t)+
               .17f*cloud(64*s,136*t)+.1f*cloud(155*s,322*t);
    float clouds=fminf(1.f,fmaxf(0.f,(band-.48f)*5.f));
    V ocean=add(make_float3(.006f,.027f,.115f),scale(make_float3(.012f,.34f,.41f),band));
    V base=mix3(ocean,make_float3(.93f,.96f,1.04f),clouds);
    return add(scale(base,.04f+1.68f*sun),scale(rim,(.25f+sun)*__expf(edge*55)));
}
__device__ bool opening(int face,V p){
    return face==5 && p.y>.157f && p.y<.935f;
}
__device__ V fixed_emission(int face,V p){
    if(opening(face,p)) return vista(p.x,p.y);
    V ice=make_float3(.26f,2.75f,5.8f), amber=make_float3(6.5f,1.08f,.095f);
    if(face==2){
        float u=fabsf(p.x-.5f);
        if(fabsf(u-.244f)<.0068f && fract01(p.z*9)<.76f) return ice;
        if(u<.044f && fabsf(fract01(p.z*6)-.42f+u*7)<.038f) return amber;
    }
    if(face==0 || face==1){
        if(fabsf(p.y-.438f)<.012f && fract01(p.z*9)<.85f) return amber;
        if(fabsf(p.y-.616f)<.024f) return ice;
    }
    if(face==3 && fabsf(fabsf(p.x-.5f)-.32f)<.024f) return ice;
    int obj=face/6;
    if(obj==1 || obj==2){
        if(face%6==3 && fabsf(fabsf(p.x-.5f)-.30f)<.008f) return amber;
        if(face%6<2 && fabsf(p.y-.0625f)<.016f) return ice;
    }
    if(obj==3 || obj==4){
        if(face%6==4 && fabsf(fabsf(p.x-.5f)-.298f)<.011f &&
           p.y>.23f && p.y<.68f && fract01(9*p.y)<.84f) return ice;
        if(face%6<2 && fabsf(p.y-.65f)<.04f) return amber;
    }
    if(obj==5 && face%6==2 && fabsf(p.x-.5f)<.225f) return make_float3(3.f,2.7f,2.1f);
    if(obj==6 && face%6==4 && fabsf(p.y-.0625f)<.012f) return amber;
    return gray(0);
}
__device__ V albedo(int face,V p){
    if(opening(face,p)) return gray(.008f);
    V steel=make_float3(.18f,.235f,.31f), chalk=make_float3(.63f,.67f,.69f);
    V gold=make_float3(.91f,.36f,.035f);
    float u=fabsf(p.x-.5f);
    if(face==2){
        float a=line_dist(p.x*12),b=line_dist(p.z*9);
        if(a<.012f || b<.011f) return gray(.018f);
        if(a<.031f && b<.037f) return gray(.68f);
        if(fabsf(u-.198f)<.004f || fabsf(u-.216f)<.002f) return gold;
        if(fabsf(u-.135f)<.011f && line_dist(p.z*9)<.045f) return chalk;
        if(u<.055f && p.z>.12f && p.z<.76f && line_dist(p.z*9)<.04f) return gold;
        return scale(steel,.63f+.48f*noise_cell(int(p.x*12),int(p.z*9)));
    }
    int obj=face/6;
    if(obj==1 || obj==2){
        if(face%6==3 && u<.343f) return fract01((u+p.z)*29)<.5f?gold:gray(.025f);
        if(line_dist(p.z*18)<.045f) return gray(.02f);
        return scale(steel,.48f);
    }
    if(obj==3 || obj==4){
        if(p.y<.20f) return fract01(34*(u+p.y+p.z))<.52f?gold:gray(.034f);
        if(line_dist(p.y*9)<.038f || u>.375f || u<.289f) return gray(.046f);
        return (p.y>.57f && p.y<.68f)?gold:chalk;
    }
    if(face<2){
        float y=fract01(p.y*9),z=fract01(p.z*9);
        if(z<.095f || y<.045f || (y<.25f && line_dist(p.y*54)<.17f)) return gray(.035f);
        if(p.y>.335f && p.y<.39f) return gold;
        return scale(steel,.64f+.53f*noise_cell(int(p.y*9),int(p.z*9)));
    }
    if(face==3) return line_dist(p.x*18)<.12f?gray(.045f):steel;
    return line_dist(p.x*9)<.045f?gray(.05f):steel;
}

// A room and each solid have six diffuse faces. Conductor IDs follow.
#define METAL_BASE (6*(BOX_COUNT+1))
__device__ V unit(V d){return scale(d,rsqrtf(fmaxf(dot3(d,d),1e-25f)));}
__device__ V cross3(V a,V b){
    return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
__device__ V gray(float a){return make_float3(a,a,a);}
__device__ V mix3(V a,V b,float t){return add(a,scale(sub(b,a),t));}
__device__ float fifth(float x){float s=x*x;return s*s*x;}
__device__ float line_dist(float x){return fabsf(fract01(x+.5f)-.5f);}
__device__ float grain(float x,float y){
    float ring=x*132.f+2.4f*sinf(x*17+y*5)+.9f*sinf(x*34-y*9);
    return .89f+.065f*sinf(ring)+.045f*sinf(4*ring+.4f*sinf(80*x+12*y));
}
#ifdef ORBITAL
__device__ V albedo(int face,V p);
__device__ V fixed_emission(int face,V p);
__device__ V axis_scale(int id);
__device__ float metal_roughness(int id);
__device__ V hull_color(int id,V n);
#else
__device__ V albedo(int face,V p){
    if(face==0) return make_float3(.77f,.051f,.028f); // vermilion
    if(face==1) return make_float3(.028f,.53f,.31f);  // jade
    if(face==2){
        float u=p.x*6,v=p.z*6;
        if(fminf(line_dist(u),line_dist(v))<.009f) return gray(.16f);
        float tile=(int(u)+int(v))%2?.54f:.77f;
        float vein=sinf(18*p.x+35*p.z+2*sinf(14*p.x+8*p.z)+.4f*sinf(50*p.z));
        return scale(make_float3(.99f,.94f,.83f),tile*(.975f+.025f*vein-.12f*fifth(fabsf(vein))));
    }
    if(face==3) return gray(.84f);
    if(face==4){
        if(p.x>.17f && p.x<.83f && p.y<.78f){
            if(p.y>.18f && p.y<.68f && line_dist(p.x*7)<.020f) return gray(.63f);
            return scale(make_float3(.15f,.19f,.24f),.75f+.25f*grain(p.x,p.y));
        }
        return gray(.67f);
    }
    if(face==5){
        if(p.x<.36f){
            float slat=fract01(p.x*36.f);
            return scale(make_float3(.50f,.226f,.087f),
                grain(p.x,p.y)*(slat<.15f?.16f:slat<.24f?.54f:1.f));
        }
        return make_float3(.82f,.79f,.71f);
    }
    if(face<12){
        if(p.y<.022f) return gray(.20f);
        return scale(make_float3(.83f,.77f,.66f),.96f+.04f*sinf(50*p.y+3*sinf(23*p.x+14*p.z)));
    }
    if(p.y>.19f && p.y<.201f) return make_float3(.76f,.46f,.14f);
    return make_float3(.034f,.061f,.106f);
}
#endif
__device__ bool is_light(int face,V p,const V* scene){
    return face==3 && p.x>=scene[2].x && p.x<scene[2].x+scene[3].x &&
           p.z>=scene[2].z && p.z<scene[2].z+scene[3].z;
}
__device__ V emitted(int face,V p,const V* scene){
    V e=is_light(face,p,scene)?scene[4]:gray(0);
#ifdef ORBITAL
    e=add(e,fixed_emission(face,p));
#endif
    return e;
}
__device__ float sphere_t(V p,V d,float4 ball){
    V v=sub(make_float3(ball.x,ball.y,ball.z),p);
    float b=dot3(v,d), disc=b*b-dot3(v,v)+ball.w*ball.w;
    if(disc<=0.f || b<=0.f) return 1e20f;
    float t=b-sqrtf(disc);
    return t>1e-6f?t:1e20f;
}
__device__ float metal_t(V p,V d,float4 b,int id,float margin=0.f){
#ifdef ORBITAL
    // Solve in the unit sphere frame. The largest inverse axis also bounds
    // the camera footprint after transformation, including at silhouettes.
    V a=axis_scale(id);
    V v=mul(a,sub(make_float3(b.x,b.y,b.z),p)), dir=mul(a,d);
    float m=dot3(dir,dir),h=dot3(v,dir);
    float r=b.w+margin*fmaxf(a.x,fmaxf(a.y,a.z));
    float disc=h*h-m*(dot3(v,v)-r*r);
    if(disc<=0.f || h<=0.f) return 1e20f;
    float t=(h-sqrtf(disc))/m;
    return t>1e-6f?t:1e20f;
#else
    b.w+=margin;
    return sphere_t(p,d,b);
#endif
}
__device__ int cast_ray(V &p,V d,const V* scene,const float4* balls,V &n){
    V end=p;
    int face=intersect(end,d,scene,n),id=-1;
    float t=dot3(sub(end,p),d);
    #pragma unroll
    for(int j=0;j<4;j++){
        float s=metal_t(p,d,balls[j],j);
        if(s<t){t=s;id=j;}
    }
    if(id<0){p=end;return face;}
    p=add(p,scale(d,t));
    float4 b=balls[id];
    V local=sub(p,make_float3(b.x,b.y,b.z));
#ifdef ORBITAL
    V a=axis_scale(id);
    local=mul(local,mul(a,a));
#endif
    n=unit(local);
    return METAL_BASE+id;
}
__device__ V offset_point(V p,V n){
    p=add(p,scale(n,2.e-6f));
    return make_float3(inside(p.x),inside(p.y),inside(p.z));
}
// Isotropic GGX visible-normal sampling in the stretched local frame.
// A smooth silver sphere uses the exact mirror limit.
__device__ bool scatter(int id,V &p,V &d,V n,V &weight,unsigned &state,float u=-1,float v2=-1){
#ifdef ORBITAL
    const float rough=metal_roughness(id);
    V f0=hull_color(id,n);
#else
    const float rough=id==0?.145f:id==1?.245f:id==2?0.f:.075f;
    V f0=id==0?make_float3(.99f,.64f,.18f):id==1?make_float3(.052f,.18f,.81f):
         id==2?make_float3(.94f,.96f,.98f):make_float3(.96f,.46f,.28f);
#endif
    V v=scale(d,-1.f),h=n;
    if(rough>0){
        V tangent=unit(cross3(fabsf(n.z)<.99f?make_float3(0,0,1):make_float3(1,0,0),n));
        V bitan=cross3(n,tangent);
        V vh=unit(make_float3(rough*dot3(v,tangent),rough*dot3(v,bitan),fmaxf(0.f,dot3(v,n))));
        V t1=vh.z<.99999f?unit(make_float3(-vh.y,vh.x,0)):make_float3(1,0,0);
        V t2=cross3(vh,t1);
        float radius=sqrtf(u<0?random01(state):u),s,c;
        sincosf(6.28318531f*(v2<0?random01(state):v2),&s,&c);
        float x=radius*c, blend=.5f*(1.f+vh.z);
        float y=(1.f-blend)*sqrtf(fmaxf(0.f,1.f-x*x))+blend*radius*s;
        V nh=add(add(scale(t1,x),scale(t2,y)),scale(vh,sqrtf(fmaxf(0.f,1.f-x*x-y*y))));
        h=unit(add(scale(n,fmaxf(0.f,nh.z)),scale(add(scale(tangent,nh.x),scale(bitan,nh.y)),rough)));
    }
    float vh=fminf(1.f,fmaxf(0.f,dot3(v,h)));
    d=unit(sub(scale(h,2*vh),v));
    float nl=dot3(n,d);
    if(nl<=0.f) return false;
    float g=2*nl/(nl+sqrtf(rough*rough+(1-rough*rough)*nl*nl));
    weight=mul(weight,scale(mix3(f0,gray(1.f),fifth(1.f-vh)),g));
    p=offset_point(p,n);
    return true;
}
// Marginalize the specular chain between two diffuse vertices.
__device__ int diffuse_hit(V &p,V d,const V* scene,const float4* balls,
                           V &weight,unsigned &state,float u=-1,float v=-1){
    V n;
    for(int j=0;j<=8;j++){
        int face=cast_ray(p,d,scene,balls,n);
        if(face<METAL_BASE) return face;
        if(!scatter(face-METAL_BASE,p,d,n,weight,state,j? -1:u,j? -1:v)) break;
    }
    weight=gray(0);
    return -1;
}
__device__ int patch_at(V p,int face,const int* lut,int factor){
    int a=(face%6)/2, u=(a+1)%3, v=(a+2)%3;
    int n=9*factor;
    int x=min(n-1,max(0,int(lane(p,u)*n))), y=min(n-1,max(0,int(lane(p,v)*n)));
    int parent=lut[81*face+9*(x/factor)+y/factor];
    return (parent*factor+x%factor)*factor+y%factor;
}
struct PatchSampler {
    V center,n,du,dv;
    float w,sx,sy,sz,sw;
    int face;
    __device__ __forceinline__ void ray(float4 q,V &p,V &d) const{
        V origin=add(center,add(scale(du,fract01(q.x+sx)-.5f),scale(dv,fract01(q.y+sy)-.5f)));
        p=offset_point(origin,n);
        float r2=fract01(q.z+sz),s,c;
        sincosf(6.28318531f*fract01(q.w+sw),&s,&c);
        d=add(scale(n,sqrtf(1.f-r2)),scale(add(scale(du,c),scale(dv,s)),sqrtf(r2)/w));
    }
};
__device__ __forceinline__ PatchSampler make_sampler(int i,int factor,
        const V* centers,const V* normals,const int* faces){
    int parent=i/(factor*factor);
    int face=faces[parent],axis=(face%6)/2,u=(axis+1)%3,v=(axis+2)%3;
    V n=normals[parent];
    float w=1.f/(9*factor);
    V du=make_float3(u==0?w:0,u==1?w:0,u==2?w:0);
    V dv=make_float3(v==0?w:0,v==1?w:0,v==2?w:0);
    V center=add(centers[parent],add(scale(du,(i/factor)%factor+.5f-.5f*factor),
                                     scale(dv,i%factor+.5f-.5f*factor)));
    unsigned shift=12345u+i;
    float sx=random01(shift),sy=random01(shift),sz=random01(shift),sw=random01(shift);
    return {center,n,du,dv,w,sx,sy,sz,sw,face};
}
__device__ __forceinline__ int trace_link(V p,V d,int index,const int* lut,
        const V* scene,const float4* balls,int factor,int* missed,uchar4 &weight){
    V beta=gray(1);
    unsigned state=0x739f25abu+index;
    int hit=diffuse_hit(p,d,scene,balls,beta,state);
    int id=hit<0?0:patch_at(p,hit,lut,factor);
    if(id<0){atomicAdd(missed,1);id=0;beta=gray(0);}
    weight=make_uchar4(beta.x*255+.5f,beta.y*255+.5f,beta.z*255+.5f,0);
    return id;
}
extern "C" __global__ void build_material_links(const V* centers,const V* normals,
    const int* faces,const int* lut,const V* scene,const float4* balls,
    const float4* samples,int* hits,uchar4* weights,V* colors,V* lights,
    int factor,int spp,int* missed){
    int i=blockIdx.x;
    PatchSampler patch=make_sampler(i,factor,centers,normals,faces);
    if(threadIdx.x==0){
        colors[i]=albedo(patch.face,patch.center);
        lights[i]=emitted(patch.face,patch.center,scene);
    }
    for(int j=threadIdx.x;j<spp;j+=256){
        V p,d;
        patch.ray(samples[j],p,d);
        int index=i*spp+j;
        uchar4 weight;
        hits[index]=trace_link(p,d,index,lut,scene,balls,factor,missed,weight);
        weights[index]=weight;
    }
}
extern "C" __global__ void gather_material(const int* hits,const uchar4* weights,
    const V* incoming,V* result,int spp){
    __shared__ V accum[256];
    int i=blockIdx.x,t=threadIdx.x;
    V l=gray(0);
    for(int j=t;j<spp;j+=256){
        int k=i*spp+j;
        uchar4 q=weights[k];
        l=add(l,mul(incoming[hits[k]],make_float3(q.x,q.y,q.z)));
    }
    accum[t]=l;
    __syncthreads();
    for(int s=128;s;s>>=1){
        if(t<s) accum[t]=add(accum[t],accum[t+s]);
        __syncthreads();
    }
    if(t==0) result[i]=scale(accum[0],1.f/(255*spp));
}

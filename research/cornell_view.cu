// The view integrator uses either continuous camera paths or the NePT diffuse cache.
__device__ V incident(int face,V p,const int* lut,int factor,const V* cache){
    int axis=face%6/2, n=9*factor;
    int fallback=patch_at(p,face,lut,factor);
    if(fallback<0) return gray(0);
    float x=lane(p,(axis+1)%3)*n-.5f,y=lane(p,(axis+2)%3)*n-.5f;
    int ix=int(floorf(x)),iy=int(floorf(y));
    V sum=gray(0);
    for(int a=0;a<2;a++) for(int b=0;b<2;b++){
        int u=min(n-1,max(0,ix+a)),v=min(n-1,max(0,iy+b));
        int parent=lut[81*face+9*(u/factor)+v/factor];
        int k=parent<0?fallback:(parent*factor+u%factor)*factor+v%factor;
        float w=(a?x-ix:1-(x-ix))*(b?y-iy:1-(y-iy));
        sum=add(sum,scale(cache[k],w));
    }
    return sum;
}
__device__ V path_color(V p,V d,const V* scene,const float4* balls,unsigned &state){
    V l=gray(0),beta=gray(1),n;
    bool see_emitter=true;
    for(int k=0;k<32;k++){
        int face=cast_ray(p,d,scene,balls,n);
        if(face>=METAL_BASE){
            if(!scatter(face-METAL_BASE,p,d,n,beta,state)) break;
            see_emitter=true;
        }else{
            if(see_emitter && is_light(face,p,scene)) l=add(l,mul(beta,scene[4]));
#ifdef ORBITAL
            l=add(l,mul(beta,fixed_emission(face,p)));
#endif
            see_emitter=false;
            beta=mul(beta,albedo(face,p));
            p=offset_point(p,n);
            float u=random01(state), v=random01(state);
            V light=add(scene[2],make_float3(scene[3].x*u,0,scene[3].z*v));
            V delta=sub(light,p);
            float dd=dot3(delta,delta);
            float geom=dot3(n,delta)*delta.y;
            if(face!=3 && geom>0){
                V shadow=p,sn;
                if(cast_ray(shadow,unit(delta),scene,balls,sn)==3){
                    float w=scene[3].x*scene[3].z*geom/(3.14159265f*dd*dd);
                    l=add(l,scale(mul(beta,scene[4]),w));
                }
            }
            float z=2*random01(state)-1+0x1p-24f,radius=sqrtf(fmaxf(0,1-z*z)),s,c;
            sincosf(6.28318531f*random01(state),&s,&c);
            d=unit(add(n,make_float3(radius*c,radius*s,z)));
            if(dot3(d,n)<=0.f) d=n;
        }
        if(k>=4){
            float survival=fminf(.95f,fmaxf(beta.x,fmaxf(beta.y,beta.z)));
            if(random01(state)>=survival) break;
            beta=scale(beta,1.f/survival);
        }
    }
    return l;
}
extern "C" __global__ void material_view(const V* scene,const float4* balls,const int* lut,
    const V* cache,V* output,const float4* sequence,int factor,int pixels,int start,int count,int classic_mode){
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=pixels*pixels) return;
    int x=index%pixels,y=index/pixels;
    V sum=gray(0);
    unsigned scramble=index+0xf87bad05u;
    float dx=random01(scramble),dy=random01(scramble);
    float du=random01(scramble),dv=random01(scramble);
    for(int j=0;j<count;j++){
        unsigned state=unsigned(index)+unsigned(start+j)*0x9e3779b9u+0x36b2f1a1u;
        float4 q=sequence[start+j];
        float sx=fract01(q.x+dx),sy=fract01(q.y+dy);
        V p=make_float3((x+sx)/pixels,1-(y+sy)/pixels,1e-6f);
        V d=unit(sub(p,scene[5]));
        if(classic_mode){
            sum=add(sum,path_color(p,d,scene,balls,state));
        }else{
            V beta=gray(1);
            int face=diffuse_hit(p,d,scene,balls,beta,state,fract01(q.z+du),fract01(q.w+dv));
            if(face>=0){
                V l=mul(albedo(face,p),incident(face,p,lut,factor,cache));
                l=add(l,emitted(face,p,scene));
                sum=add(sum,mul(beta,l));
            }
        }
    }
    output[index]=add(output[index],sum);
}

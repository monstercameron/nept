// Only rough metal interiors are eligible for temporal reuse. Keep primary
// edges, diffuse shading (including shadows), and sharp mirrors current.
__device__ float4 sampling_features(V p,V d,V n,int id,const V* scene){
    V light=add(scene[2],scale(scene[3],.5f));
    V r=sub(d,scale(n,2.f*dot3(d,n)));
#ifdef ORBITAL
    float rough=metal_roughness(id);
#else
    float rough=id==0?.145f:id==1?.245f:.075f;
#endif
    float alignment=dot3(r,unit(sub(light,p)));
    return make_float4(4.f*rough,-dot3(n,d),r.y,alignment);
}
#ifndef CUSTOM_SCORE
__device__ float score(float4 x,const float* w){
    // Packed 4 -> 8 -> 1 ReLU network. Predict expected 32-sample RGB error.
    float y=w[48];
    #pragma unroll
    for(int i=0;i<8;i++){
        const float* a=w+4*i;
        y+=w[40+i]*fmaxf(0.f,a[0]*x.x+a[1]*x.y+a[2]*x.z+a[3]*x.w+w[32+i]);
    }
    return y;
}
#endif
extern "C" __global__ void plan_view(const V* scene,const float4* balls,const float4* prev,
        const float* w,int pixels,int rows,int* tags,int* budget,float4* projected,
        float4* training,int learn,int fixed_budget,const int* previous_tags,int boost
#ifdef STATIC_CAMERA
        ,const int* count,const float4* terms,const V* cache,V* raw
#endif
        ){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pixels*rows) return;
    int x=i%pixels,y=i/pixels;
    V eye=view_eye(scene,pixels,rows);
    float top=film_top(pixels,rows);
    V p=make_float3((x+.5f)/pixels,top-(y+.5f)/pixels,1e-6f),n;
    V d=unit(sub(p,eye));
    float pad=ray_pad(eye,pixels);
    bool near_metal=false;
    #pragma unroll
    for(int j=0;j<4;j++){
        near_metal |= metal_t(eye,d,balls[j],j,pad)<10.f;
    }
    tags[i]=near_metal?-1:0;
    budget[i]=near_metal?256:32;
    projected[i]=make_float4(0,0,0,0);
#ifdef STATIC_CAMERA
    if(!near_metal && count[i]>0){
        V color=gray(0.f);
        for(int j=0;j<count[i];j++){
            float4 t=terms[j*pixels*rows+i];
            V incoming=t.w<0?gray(1):cache[int(t.w)];
            color=add(color,mul(make_float3(t.x,t.y,t.z),incoming));
        }
        raw[i]=color;
        budget[i]=0;
    }
#endif
    if(!near_metal) return;
    int id=cast_ray(p,d,scene,balls,n)-METAL_BASE;
    if(id<0) return;
    float4 b=balls[id],old=prev[id];
    float cosine=-dot3(n,d);
    if(cosine<.22f || b.w*(1.f-sqrtf(fmaxf(0.f,1.f-cosine*cosine)))<pad) return;
    tags[i]=id+1;
    if(id==2){budget[i]=128;return;}
#ifdef MATERIAL_TAGS
    // Protect paint boundaries without changing the object ID or ray budget.
    tags[i]+=8*hull_panel(n);
#endif
    float4 features=sampling_features(p,d,n,id,scene);
    if(learn) training[i]=features;
    V moved=add(p,make_float3(old.x-b.x,old.y-b.y,old.z-b.z));
    V delta=sub(moved,eye);
    V film=add(eye,scale(delta,(1.e-6f-eye.z)/delta.z));
    float u=film.x*pixels-.5f,v=(top-film.y)*pixels-.5f;
    float motion=sqrtf((x-u)*(x-u)+(y-v)*(y-v));
    float error=score(features,w);
    projected[i]=make_float4(u,v,motion,error);
    budget[i]=fixed_budget?fixed_budget:(error>16.f?128:error>9.f?96:error>4.f?64:32);
    // Reinvest some of the saved rays when motion is large or the old
    // screen pixel changes material. Include the same boost in the control.
    if(boost && (motion>2.f || previous_tags[i]%8!=id+1)) budget[i]+=32;
}

extern "C" __global__ void sample_view(const V* scene,const float4* balls,const int* lut,
        const V* cache,V* output,const float4* sequence,int factor,int pixels,
        int rows,const int* tags,const int* budget,const int* phase){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=pixels*rows) return;
    int tag=tags[i];
#ifdef STATIC_CAMERA
    if(!budget[i]) return;
#endif
    // Decorrelate accumulated samples. Leave unfiltered surfaces deterministic.
    unsigned shift=(tag>0 && tag!=3)?unsigned(*phase):0;
    camera_samples(scene,balls,lut,cache,output,sequence,factor,pixels,rows,i,tag!=0,budget[i],shift);
}

__device__ float luminance(V c){return .2126f*c.x+.7152f*c.y+.0722f*c.z;}
extern "C" __global__ void resolve_view(const V* raw,const int* tags,const float4* coords,
        const V* old,const int* old_tags,V* output,int pixels,int rows,int spatial,int temporal,
        const V* scene,const float* prev_light,float* reuse){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pixels*rows) return;
    int tag=tags[i],x=i%pixels,y=i/pixels;
    V fresh=raw[i];
    reuse[i]=0.f;
    if(tag<=0 || tag==3){output[i]=fresh;return;}
    if(spatial){
        // The rough BRDF is already low pass. Never mix across an object edge.
        V sum=gray(0.f);
        float mass=0.f;
        float sigma=tag%8==4?.65f:tag%8==1?.32f:.22f;
        for(int dy=-2;dy<=2;dy++) for(int dx=-2;dx<=2;dx++){
            if(x+dx<0 || y+dy<0 || x+dx>=pixels || y+dy>=rows) continue;
            int j=i+dy*pixels+dx;
            if(tags[j]!=tag) continue;
            float w=__expf(-sigma*(dx*dx+dy*dy));
            sum=add(sum,scale(raw[j],w));
            mass+=w;
        }
        fresh=scale(sum,1.f/mass);
    }
    output[i]=fresh;
    if(!temporal) return;
    float4 c=coords[i];
    int u=int(floorf(c.x)),v=int(floorf(c.y));
    float light=fabsf(scene[2].z-*prev_light);
    if(u<0 || v<0 || u+1>=pixels || v+1>=rows || c.z>10.f || light>.012f) return;
    V history=gray(0);
    for(int a=0;a<2;a++) for(int b=0;b<2;b++){
        int j=(v+b)*pixels+u+a;
        if(old_tags[j]!=tag) return;
        float weight=(a?c.x-u:1-(c.x-u))*(b?c.y-v:1-(c.y-v));
        history=add(history,scale(old[j],weight));
    }
    V diff=sub(fresh,history);
    float level=.055f+.5f*(luminance(fresh)+luminance(history));
    float change=dot3(diff,diff)/(level*level);
    // Short history in motion. Reject abrupt highlight or reflected color changes.
    float weight=.81f*fmaxf(0.f,1.f-change*1.6f)/(1.f+.105f*c.z+30.f*light);
    reuse[i]=weight;
    output[i]=mix3(fresh,history,weight);
}

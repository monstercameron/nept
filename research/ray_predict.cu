__device__ float lum(V c){return .2126f*c.x+.7152f*c.y+.0722f*c.z;}
// Evaluate visibility at the center of every potential conductor first.
// A zero ray budget on a metal means reconstruction, never a stale raw read.
__device__ bool retained(int x,int y,int tag,int phase,int mode){
    if(mode==0) return true;
    if(tag==3 && mode!=2) return true;
    if(mode==1 || tag==3) return ((x+y+phase)&1)==0;
    return ((x&1)+2*(y&1))==(phase&3);
}
extern "C" __global__ void thin_rays(const int* tags,int* budget,int width,int height,
                                    const int* counter,int mode){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=width*height) return;
    int tag=tags[i];
    if(tag==0) return;
    if(tag<0){budget[i]=96;return;}
    int x=i%width,y=i/width;
    // A thin stripe without support gets a real sample, even in sparse mode.
    bool skip=false;
    if(!retained(x,y,tag,*counter,mode)){
        for(int dy=-1;dy<=1;dy++) for(int dx=-1;dx<=1;dx++){
            int u=x+dx,v=y+dy;
            if(u>=0 && u<width && v>=0 && v<height &&
               retained(u,v,tag,*counter,mode) && tags[v*width+u]==tag) skip=true;
        }
    }
    budget[i]=skip?0:(tag==3 || mode==0?32:64);
}

__device__ float dist3(V x,V y){
    V d=sub(x,y);
    return sqrtf(dot3(d,d))/(.05f+lum(x)+lum(y));
}
template<int I,int O>
__device__ void affine(const float* x,float* y,const float* w){
    #pragma unroll
    for(int j=0;j<O;j++){
        float z=w[I*O+j];
        #pragma unroll
        for(int k=0;k<I;k++) z+=w[j*I+k]*x[k];
        y[j]=O==4?z:fmaxf(z,0.f);
    }
}

// Candidate colors are the primary measurement, two current spatial estimates,
// and validated motion-compensated history. Measurements stay in linear RGB.
extern "C" __global__ void infer_rays(const V* raw,const int* tags,const int* budget,
        const float4* coords,const V* old,const int* oldtags,V* out,int width,int height,
        const V* scene,const float* prevlight,const float* weights,int neural,
        float* records,int record){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=width*height) return;
    int tag=tags[i];
    if(tag<=0){out[i]=raw[i];return;}
    int x=i%width,y=i/width;
    bool mirror=tag==3,measured=budget[i]>0;
    // Optional guard for sharp, fully sampled reflections in the transfer test.
    if(neural==2 && mirror && measured && !record){out[i]=raw[i];return;}
    V nearSum=gray(0),wideSum=gray(0);
    float mass=0,nearMass=0,second=0;
    float sigma=tag%8==4?.65f:tag%8==1?.32f:.22f;
    for(int dy=-2;dy<=2;dy++) for(int dx=-2;dx<=2;dx++){
        int u=x+dx,v=y+dy;
        if(u<0||u>=width||v<0||v>=height) continue;
        int j=v*width+u;
        if(tags[j]!=tag || !budget[j]) continue;
        int r=dx*dx+dy*dy;
        V p=raw[j];
        float w=__expf(-sigma*r);
        wideSum=add(wideSum,scale(p,w));
        mass+=w;
        second+=w*lum(p)*lum(p);
        if(r<=2){
            float a=r==0?2.f:r==1?1.f:.5f;
            nearSum=add(nearSum,scale(p,a));
            nearMass+=a;
        }
    }
    V local=scale(nearSum,1.f/nearMass),wide=scale(wideSum,1.f/mass);
    V fresh=measured?raw[i]:local;
    float4 c=coords[i];
    int u=int(floorf(c.x)),v=int(floorf(c.y));
    float light=fabsf(scene[2].z-*prevlight);
    bool valid=!mirror && u>=0 && v>=0 && u+1<width && v+1<height && c.z<=10.f && light<=.012f;
    V prior=gray(0);
    if(valid){
        for(int a=0;a<2;a++) for(int b=0;b<2;b++){
            int j=(v+b)*width+u+a;
            if(oldtags[j]!=tag) valid=false;
            float w=(a?c.x-u:1-(c.x-u))*(b?c.y-v:1-(c.y-v));
            prior=add(prior,scale(old[j],w));
        }
    }
    if(!valid) prior=wide;
    V rgb[4]={fresh,local,wide,prior};
    float level=lum(wide);
    float sd=sqrtf(fmaxf(0.f,second/mass-level*level))/(.05f+level);
    float f[12]={float(measured),float(mirror),c.w/24.f,c.z*.1f,float(valid),
        level,dist3(fresh,local),dist3(local,wide),dist3(prior,local),sd,nearMass*.125f,mass*.1f};
    for(int j=0;j<12;j++) f[j]=fminf(4.f,fmaxf(0.f,f[j]));
    if(record){
        float* row=records+24*i;
        for(int j=0;j<12;j++) row[j]=f[j];
        for(int j=0;j<4;j++){
            row[12+3*j]=rgb[j].x; row[13+3*j]=rgb[j].y; row[14+3*j]=rgb[j].z;
        }
    }
    if(neural){
        float h[16],g[8],z[4];
        affine<12,16>(f,h,weights);
        affine<16,8>(h,g,weights+208);
        affine<8,4>(g,z,weights+344);
        float peak=fmaxf(fmaxf(z[0],z[1]),fmaxf(z[2],z[3]));
        V sum=gray(0); float total=0;
        for(int j=0;j<4;j++){
            float w=__expf(z[j]-peak);
            sum=add(sum,scale(rgb[j],w));total+=w;
        }
        out[i]=scale(sum,1.f/total);
    }else{
        // Preserve the HD history rule in the matched hand-written control.
        V delta=sub(wide,prior);
        float l=.055f+.5f*(level+lum(prior));
        float a=.81f*fmaxf(0.f,1.f-1.6f*dot3(delta,delta)/(l*l))/(1.f+.105f*c.z+30.f*light);
        out[i]=mirror?fresh:mix3(wide,prior,a);
    }
}

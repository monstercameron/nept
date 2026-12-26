// One block per measured patch. Each phase owns a separate previous pose.
extern "C" __global__ void measure(const int* hits,const uchar4* weights,
        const float* incoming,float* base,float* slope,const int* schedule,
        const int* phase,int period){
    int i=schedule[phase[0]*gridDim.x+blockIdx.x], t=threadIdx.x;
    if(i<0) return;
    float sum[3]={0,0,0};
    #pragma unroll
    for(int j=0;j<4;j++){
        int k=i*1024+t+256*j;
        uchar4 w=weights[k];
        const float* rgb=incoming+3*hits[k];
        sum[0]+=w.x*rgb[0];sum[1]+=w.y*rgb[1];sum[2]+=w.z*rgb[2];
    }
    __shared__ float scratch[3][256];
    for(int c=0;c<3;c++) scratch[c][t]=sum[c];
    __syncthreads();
    for(int s=128;s;s>>=1){
        if(t<s) for(int c=0;c<3;c++) scratch[c][t]+=scratch[c][t+s];
        __syncthreads();
    }
    if(t<3){
        float y=scratch[t][0]*(1.f/(255*1024));
        slope[3*i+t]=(y-base[3*i+t])/period;
        base[3*i+t]=y;
    }
}

template<int I,int O>
__device__ void layer(const float* x,float* y,const float* w){
    #pragma unroll
    for(int j=0;j<O;j++){
        float z=w[I*O+j];
        #pragma unroll
        for(int k=0;k<I;k++) z+=w[j*I+k]*x[k];
        y[j]=O==2?1.f/(1.f+expf(-z)):fmaxf(z,0.f);
    }
}

extern "C" __global__ void estimate(const float* base,const float* slope,
        const float* rho,const float* centers,const float4* balls,const float* lamp,
        const float* lamp_speed,const float* pos,const int* phase,const int* labels,
        const int* neighbors,const float* w,float* output,int patches,int period,int learned){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=3*patches) return;
    int i=idx/3, c=idx%3, label=labels[i], k=phase[0];
    int age=(k-label+period)%period;
    float y=base[idx];
    if(age){
        float avg=0,local[4];
        #pragma unroll
        for(int j=0;j<4;j++){
            local[j]=slope[3*neighbors[4*(k*patches+i)+j]+c];
            avg+=.25f*local[j];
        }
        float own=slope[idx],a=w[0],b=w[1];
        if(learned){
            float spread=0,dist=10.f;
            #pragma unroll
            for(int j=0;j<4;j++){
                spread+=.25f*fabsf(local[j]-avg);
                float4 s=balls[j];
                float dx=centers[3*i]-s.x,dy=centers[3*i+1]-s.y,dz=centers[3*i+2]-s.z;
                dist=fminf(dist,sqrtf(dx*dx+dy*dy+dz*dz)-s.w);
            }
            float scale=100.f/(y+.1f);
            float turn=16.f*(pos[0]-lamp[label])*lamp_speed[label]/age;
            float x[9]={fabsf(own)*scale,fabsf(avg)*scale,spread*scale,
                        fabsf(own-avg)*scale,y,rho[idx],5.f*fmaxf(0.f,dist),
                        float(age)/period,turn};
            for(int j=0;j<9;j++) x[j]=fmaxf(-6.f,fminf(6.f,x[j]));
            float h[16],g[8],out[2];
            layer<9,16>(x,h,w);
            layer<16,8>(h,g,w+160);
            layer<8,2>(g,out,w+296);
            a=out[0]; b=out[1];
        }
        y+=age*(a*own+b*avg);
    }
    output[idx]=rho[idx]*fmaxf(y,0.f);
}

// For a fixed eye and static diffuse geometry, integrate the 32 primary
// sample footprints once. Their lighting values still change every frame.
// Skip any pixel touching the moving light's ceiling strip or needing >8 taps.
extern "C" __global__ void build_footprints(const V* scene,const int* lut,const float4* sequence,
        int factor,int pixels,int rows,int* count,float4* terms){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pixels*rows) return;
    count[i]=0;
    int x=i%pixels,y=i/pixels;
    unsigned scramble=i+0xf87bad05u;
    float dx=random01(scramble),dy=random01(scramble);
    int used=0;
    float4 taps[8];
#ifdef ORBITAL
    V light=gray(0);
#endif
    for(int j=0;j<32;j++){
        float4 q=sequence[j];
        V p=make_float3((x+fract01(q.x+dx))/pixels,film_top(pixels,rows)-(y+fract01(q.y+dy))/pixels,1e-6f);
        V d=unit(sub(p,view_eye(scene,pixels,rows))),n;
        int face=intersect(p,d,scene,n);
        if(face==3 && p.x>=scene[2].x && p.x<scene[2].x+scene[3].x) return;
        int axis=face%6/2,side=9*factor;
        int fallback=patch_at(p,face,lut,factor);
        if(fallback<0) return;
        float fx=lane(p,(axis+1)%3)*side-.5f,fy=lane(p,(axis+2)%3)*side-.5f;
        int ix=int(floorf(fx)),iy=int(floorf(fy));
        V color=albedo(face,p);
#ifdef ORBITAL
        light=add(light,scale(fixed_emission(face,p),1.f/32));
#endif
        for(int a=0;a<2;a++) for(int b=0;b<2;b++){
            int u=min(side-1,max(0,ix+a)),v=min(side-1,max(0,iy+b));
            int parent=lut[81*face+9*(u/factor)+v/factor];
            int k=parent<0?fallback:(parent*factor+u%factor)*factor+v%factor;
            float w=(a?fx-ix:1-(fx-ix))*(b?fy-iy:1-(fy-iy))/32.f;
            int t=0;
            for(;t<used;t++) if(int(taps[t].w)==k) break;
            if(t==8) return;
            if(t==used) taps[used++]=make_float4(0,0,0,float(k));
            taps[t].x+=w*color.x;
            taps[t].y+=w*color.y;
            taps[t].z+=w*color.z;
        }
    }
#ifdef ORBITAL
    if(dot3(light,light)>0){
        if(used==8) return;
        taps[used++]=make_float4(light.x,light.y,light.z,-1.f);
    }
#endif
    for(int j=0;j<used;j++) terms[j*pixels*rows+i]=taps[j];
    count[i]=used;
}

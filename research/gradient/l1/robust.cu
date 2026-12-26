// CUDA passes for the robust solvers. common.h, solve.h and the head of the
// parent gpu.cu are prepended by gpu_l1.py. Same formulas as robust.py.
HD V shrink(V v,float t){ float n=sqrtf(dot(v,v)); return n>t?v*(1-t/n):V{0,0,0}; }
HD float touch(float w,V r,float d){ return w*d/sqrtf(w*dot(r,r)+d*d); }

// Weights of the quadratic that touches the pseudo-Huber energy at x.
K k_reweight(const V*x,const V*P,const V*H,const V*gx,const V*gy,const float*a,const float*b,const float*wx,
             const float*wy,V*P2,float*a2,float*wx2,float*wy2,int w,int h,const float*deltas,int which,int hist){
    float d=deltas[which];
    EACH(w*h){
        int X=i%w,Y=i/w;
        float da=touch(a[i],x[i]-P[i],d);
        V p=P[i];
        if(hist){ float db=touch(b[i],x[i]-H[i],d); p=(P[i]*da+H[i]*db)*(1/(da+db)); da=da+db; }
        P2[i]=p; a2[i]=da;
        wx2[i]=X+1<w?touch(wx[i],x[i+1]-x[i]-gx[i],d):0;
        wy2[i]=Y+1<h?touch(wy[i],x[i+w]-x[i]-gy[i],d):0;
    }
}
// One splitting update: shrink the residuals, update the duals, write shifted targets.
HD V split(V r,V&d,float w,float kappa){
    if(w<=0){ d=V{0,0,0}; return d; }
    V v=r+d,z=shrink(v,kappa/sqrtf(w));
    d=v-z; return z-d;
}
K k_split(const V*x,const V*P,const V*gx,const V*gy,const float*a,const float*wx,const float*wy,
          V*da,V*dx,V*dy,V*P2,V*gx2,V*gy2,int w,int h,const float*kappa){
    EACH(w*h){
        int X=i%w,Y=i/w; V o{0,0,0};
        V ra=x[i]-P[i],rx=X+1<w?x[i+1]-x[i]-gx[i]:o,ry=Y+1<h?x[i+w]-x[i]-gy[i]:o;
        V a0=da[i],x0=dx[i],y0=dy[i];
        P2[i]=P[i]+split(ra,a0,a[i],*kappa);
        gx2[i]=gx[i]+split(rx,x0,X+1<w?wx[i]:0,*kappa);
        gy2[i]=gy[i]+split(ry,y0,Y+1<h?wy[i]:0,*kappa);
        da[i]=a0; dx[i]=x0; dy[i]=y0;
    }
}
// Primal-dual: y lives in the unit ball, step sizes follow Pock and Chambolle 2011.
HD V ball(V v){ float n=sqrtf(dot(v,v)); return n>1?v*(1/n):v; }
K k_dual(const V*bar,const V*gx,const V*gy,const float*wx,const float*wy,V*yx,V*yy,int w,int h,const float*omega){
    float s=*omega*.5f;
    EACH(w*h){
        int X=i%w,Y=i/w; V o{0,0,0};
        yx[i]=X+1<w&&wx[i]>0?ball(yx[i]+(bar[i+1]-bar[i]-gx[i])*s):o;
        yy[i]=Y+1<h&&wy[i]>0?ball(yy[i]+(bar[i+w]-bar[i]-gy[i])*s):o;
    }
}
K k_primal(V*x,V*bar,const V*P,const float*a,const float*wx,const float*wy,const V*yx,const V*yy,int w,int h,
           const float*omega){
    EACH(w*h){
        int X=i%w,Y=i/w; V q{0,0,0};
        float ra=sqrtf(a[i]),sum=ra,r;
        if(X+1<w){ r=sqrtf(wx[i]);   sum+=r; q=q-yx[i]*r; }
        if(X)    { r=sqrtf(wx[i-1]); sum+=r; q=q+yx[i-1]*r; }
        if(Y+1<h){ r=sqrtf(wy[i]);   sum+=r; q=q-yy[i]*r; }
        if(Y)    { r=sqrtf(wy[i-w]); sum+=r; q=q+yy[i-w]*r; }
        float tau=1/(*omega*sum);
        V n=P[i]+shrink(x[i]-q*tau-P[i],tau*ra);
        bar[i]=n*2-x[i]; x[i]=n;
    }
}

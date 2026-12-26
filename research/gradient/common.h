#pragma once
#ifdef __CUDACC__
#define HD __device__ __forceinline__
#else
#include <cmath>
#define HD static inline
#endif
struct V { float x,y,z; };
HD V operator+(V a,V b){return V{a.x+b.x,a.y+b.y,a.z+b.z};}
HD V operator-(V a,V b){return V{a.x-b.x,a.y-b.y,a.z-b.z};}
HD V operator*(V a,V b){return V{a.x*b.x,a.y*b.y,a.z*b.z};}
HD V operator*(V a,float s){return V{a.x*s,a.y*s,a.z*s};}
HD float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
HD float minf(float a,float b){return a<b?a:b;}
HD float maxf(float a,float b){return a>b?a:b;}
HD V unit(V a){return a*(1/sqrtf(dot(a,a)+1e-30f));}

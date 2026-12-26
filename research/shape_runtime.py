"""Specialize the sampling MLP at compile time and optionally cache diffuse ray footprints."""
from functools import lru_cache

import torch

from cornell import ROOT, launch
from reconstruct import Reconstruction, SIZE

OUT = ROOT/"shape_results"
SELECTED = "4_12_6_1"


def score_source(name, gain):
    if name == "baseline":
        return ""
    source = ["#define CUSTOM_SCORE 1", "__device__ float score(float4 x,const float* w){"]
    if name == "fixed":
        return "\n".join(source+["return 0.f;}"])
    dims = list(map(int, name.split("_")))
    if dims[0] not in (4,8) or dims[-1]!=1 or not all(1<=d<=64 for d in dims):
        raise ValueError(name)
    features = "x.x,x.y,x.z,x.w"
    if dims[0] == 8:
        features += ",x.x*x.w,x.w*x.w,5.f*fmaxf(0.f,x.w-.8f),x.y*x.y"
    source.append(f"float a0[{dims[0]}]={{{features}}};")
    offset = 0
    for i,(a,b) in enumerate(zip(dims, dims[1:])):
        activation = "fmaxf(0.f,z)" if i < len(dims)-2 else "z"
        source.append(f"""
        float a{i+1}[{b}];
        #pragma unroll
        for(int j=0;j<{b};j++){{
            float z=w[{offset+a*b}+j];
            #pragma unroll
            for(int k=0;k<{a};k++) z+=a{i}[k]*w[{offset}+j*{a}+k];
            a{i+1}[j]={activation};
        }}""")
        offset += (a+1)*b
    source.append(f"return a{len(dims)-1}[0]*{float(gain):.8f}f;}}")
    return "\n".join(source)


@lru_cache(None)
def kernel(name, policy="baseline", gain=1., cached=False):
    source = "#define BOX_COUNT 2\n"
    if cached:
        source += "#define STATIC_CAMERA 1\n"
    files = ("classic.cu","refine.cu","cornell.cu","cornell_view.cu","adaptive.cu")
    source += "\n".join((ROOT/f).read_text() for f in files)
    source += "\n"+score_source(policy, gain)+"\n"+(ROOT/"reconstruct.cu").read_text()
    source += "\n"+(ROOT/"static_camera.cu").read_text()
    return torch.cuda._compile_kernel(source, name)


class ShapeCamera(Reconstruction):
    """Recreate when camera, static geometry, surface materials or Sobol samples change."""
    def __init__(self, scene, policy, gain=1., cached=True, size=SIZE, weights=None,
                 factory=kernel):
        k = dict(plan_view=factory("plan_view",policy,gain,cached),
                 sample_view=factory("sample_view",cached=cached),
                 resolve_view=factory("resolve_view"))
        super().__init__(scene, k, size, fixed=80 if policy=="fixed" else 0)
        if policy not in ("baseline","fixed"):
            if weights is None:
                weights = torch.load(OUT/"weights.pt", map_location="cpu", weights_only=True)[policy]
            dims = list(map(int,policy.split("_")))
            if weights.numel()!=sum((a+1)*b for a,b in zip(dims,dims[1:])):
                raise ValueError("Weights do not match the selected shape")
            self.weights = weights.contiguous().float().cuda()
        if cached:
            self.count = torch.empty_like(self.tags)
            self.terms = torch.empty((8,self.height,self.width,4), device="cuda")
            launch(factory("build_footprints"), self.blocks, scene.scene, scene.geom.lut,
                   scene.sequence, scene.factor, self.width, self.height, self.count, self.terms)

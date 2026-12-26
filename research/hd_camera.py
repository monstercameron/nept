"""Full HD Fast camera with compacted camera work and fused output conversion."""
from functools import lru_cache

import torch

from adaptive import FULL_HD
from cornell import ROOT, launch
from shape_runtime import ShapeCamera, SELECTED


@lru_cache(None)
def hd_kernels():
    files = ("classic.cu","refine.cu","cornell.cu","cornell_view.cu","adaptive.cu","hd_camera.cu")
    code = "#define BOX_COUNT 2\n" + "\n".join((ROOT/f).read_text() for f in files)
    return {k:torch.cuda._compile_kernel(code,k) for k in ("queue_pixels","trace_queue","pack_rgb")}


class HDCamera(ShapeCamera):
    def __init__(self, scene, profile=0, size=FULL_HD, *, policy=SELECTED, factory=None):
        super().__init__(scene, policy, size=size, **({"factory":factory} if factory else {}))
        self.hd = (hd_kernels() if factory is None else
                   {k:factory(k) for k in ("queue_pixels","trace_queue","pack_rgb")})
        self.profile = profile
        self.work = torch.empty_like(self.tags)
        self.total = torch.empty_like(self.phase)

    def sample(self, cache):
        s = self.scene
        self.total.zero_()
        launch(self.hd["queue_pixels"],self.blocks,self.tags.numel(),self.budget,self.tags,
               self.work,self.total,self.profile)
        launch(self.hd["trace_queue"],min(4096,self.blocks),s.scene,s.balls,s.geom.lut,
               cache,self.raw,s.sequence,s.factor,self.width,self.height,self.tags,
               self.budget,self.phase,self.work,self.total)

    def pack(self, image, bgr):
        rgb = torch.empty_like(image,dtype=torch.uint8)
        launch(self.hd["pack_rgb"],self.blocks,image,rgb,self.tags.numel(),int(bgr))
        return rgb

"""Estimate reflected pixel colors from sparse camera samples and valid history."""
from functools import lru_cache

import torch
from torch import nn
from adaptive import FULL_HD
from cornell import ROOT,launch
from hd_camera import HDCamera
from orbital import Bay,panel_kernel

OUT = ROOT/"ray_results"


def network():
    return nn.Sequential(nn.Linear(12,16),nn.ReLU(),nn.Linear(16,8),nn.ReLU(),
                         nn.Linear(8,4),nn.Softmax(dim=-1))


@lru_cache(None)
def kernels():
    src = "\n".join((ROOT/f).read_text() for f in ("classic.cu","refine.cu","cornell.cu","ray_predict.cu"))
    return [torch.cuda._compile_kernel(src,key) for key in ("thin_rays","infer_rays")]


class RayCamera(HDCamera):
    def __init__(self,scene,mode,learned=True,*,record=False,size=FULL_HD,local=False,protect=False):
        super().__init__(scene,size=size,factory=panel_kernel if isinstance(scene,Bay) else None)
        self.mode = {"dense":0,"half":1,"quarter":2,"guard":3}[mode]
        self.thin,self.infer = kernels()
        self.neural = 2 if learned and protect else int(learned)
        self.record = int(record)
        self.records = torch.empty((*self.tags.shape,24) if record else (1,),device="cuda")
        self.net = torch.zeros(1,device="cuda")
        if learned:
            folder = OUT/"local" if local else OUT
            state = torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)
            self.net = torch.cat([v.flatten() for v in state.values()]).cuda()
            assert self.net.numel()==380

    def __call__(self,size,spp,cache):
        assert size==self.size and spp==256
        self.plan(boost=True,cache=cache)
        launch(self.thin,self.blocks,self.tags,self.budget,self.width,self.height,
               self.phase,self.mode)
        self.sample(cache)
        result = torch.empty_like(self.history)
        launch(self.infer,self.blocks,self.raw,self.tags,self.budget,self.projected,
               self.history,self.old_tags,result,self.width,self.height,self.scene.scene,
               self.light,self.net,self.neural,self.records,self.record)
        self.history.copy_(result)
        self.old_tags.copy_(self.tags)
        self.light.copy_(self.scene.scene[2,2])
        self.prev.copy_(self.scene.balls)
        self.phase.add_(1)
        return result

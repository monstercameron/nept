"""Interleaved diffuse transport with learned or fixed spatial extrapolation."""
from functools import lru_cache
import torch

from cornell import ROOT,launch
from orbital import STRUCTURE, Bay
from predict_data import OUT, centers
from predict_train import TEN,stencil


@lru_cache(None)
def kernels(orbital):
    files = ["classic.cu","refine.cu","cornell.cu"]
    prefix = "#define PATCH_SCHEDULE 1\n#define BOX_COUNT 2\n"
    if orbital:
        prefix = f"#define PATCH_SCHEDULE 1\n#define BOX_COUNT {len(STRUCTURE)}\n#define ORBITAL 1\n"
        files.append("orbital.cu")
    src = prefix+"\n".join((ROOT/f).read_text() for f in files+["selective_tile.cu"])
    cu = (ROOT/"predict.cu").read_text()
    return (torch.cuda._compile_kernel(src,"tile_links"),
            torch.cuda._compile_kernel(cu,"measure"),torch.cuda._compile_kernel(cu,"estimate"))


class Predictor:
    """Owns its path index. Every patch is measured once per period."""
    def __init__(self, s, index, initial, period, method):
        if s.factor!=8 or s.spp!=1024 or index.queue is not None or index.s is not s:
            raise ValueError("Requires a tiled index, 8x8 patches and 1024 samples")
        self.s, self.index, self.period = s,index,period
        labels,lookup = stencil(s.p,period)
        self.labels,self.neighbors = labels.int(),lookup.contiguous().int()
        groups = [torch.where(labels==j)[0] for j in range(period)]
        # Both CUDA kernels ignore the -1 rows in short phases.
        self.schedule = torch.nn.utils.rnn.pad_sequence(
            groups,batch_first=True,padding_value=-1).int().contiguous()
        self.tile,self.measure,self.estimate = kernels(isinstance(s,Bay))
        self.phase = torch.zeros(1,dtype=torch.int32,device="cuda")
        self.poses = s.balls.repeat(period,1,1)
        self.base = torch.empty_like(initial)
        self.slope = torch.empty_like(initial)
        self.lamp = torch.zeros(period,device="cuda")
        self.lamp_speed = torch.zeros_like(self.lamp)
        self.pos = centers(s)
        self.learned = int(method in ("neural","frozen"))
        if self.learned:
            folder = TEN if period==10 and method=="neural" else OUT
            state = torch.load(folder/"predict.pt",weights_only=True,map_location="cpu")
            self.w = torch.cat([v.flatten() for v in state.values()]).cuda()
            assert self.w.numel()==314
        else:
            # Damped constant-velocity prediction and local interpolation controls.
            a,b = {"hold":(0.,0.),"fixed":(.5,.25),"linear":(1.,0.)}[method]
            self.w = torch.tensor([a,b],device="cuda")
        self.reset(initial)

    def reset(self,initial):
        # At capture all dry runs use pose zero, so every cache partition is current.
        self.poses.copy_(self.s.balls.expand_as(self.poses))
        self.phase.zero_()
        self.base.copy_(initial/self.s.rho)
        self.slope.zero_()
        self.lamp.zero_()
        self.lamp_speed.zero_()

    def refresh(self):
        k = self.phase.long()
        self.index.prev.copy_(self.poses.index_select(0,k)[0])
        self.index.update(scheduled=(self.tile,self.schedule,self.phase))
        self.poses.index_copy_(0,k,self.s.balls[None])

    def correct(self,e,pos,history):
        s = self.s
        incoming = e+history
        launch(self.measure,self.schedule.shape[1],s.hits,s.weights,incoming,self.base,
               self.slope,self.schedule,self.phase,self.period)
        out = torch.empty_like(history)
        launch(self.estimate,(3*s.p+255)//256,self.base,self.slope,s.rho,self.pos,
               s.balls,self.lamp,self.lamp_speed,pos,self.phase,self.labels,
               self.neighbors,self.w,out,s.p,self.period,self.learned)
        k = self.phase.long()
        speed = (pos-self.lamp.index_select(0,k))/self.period
        self.lamp_speed.index_copy_(0,k,speed)
        self.lamp.index_copy_(0,k,pos.reshape(1))
        self.phase.add_(1).remainder_(self.period)
        return out

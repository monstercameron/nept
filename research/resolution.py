"""Matched-view NePT resolution sweep and synchronized rendering benchmarks."""
from pathlib import Path
from time import perf_counter
from statistics import median
import json

import torch
from PIL import Image

from rooms import Room
from solver import NePT, iterate
from compare import BATCH, SIZE, DEPTH

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"resolution"
SPP = 4096
REPEATS = 7
PIXELS = SIZE*SIZE


def clock():
    torch.cuda.synchronize()
    return perf_counter()*1000


def launch(kernel, blocks, *args):
    kernel(grid=(blocks,1,1), block=(256,1,1), args=list(args))


def display(linear):
    return ((linear/(1+linear))**(1/2.2)*255).round().byte().cpu().numpy()


class Scene:
    def __init__(self, seed):
        self.seed = seed
        r = Room(9, seed, "cuda")
        self.room = r
        self.rho, self.e = r.material(seed+1000, bright=True)
        lamp = r.pos[self.e[:,0]>0]
        low = lamp.amin(0) - torch.tensor([.5, 0., .5], device="cuda")/r.n
        span = 2*(lamp.mean(0)-low)
        eye = torch.tensor([.5,.56,-1.05], device="cuda")
        self.scene = torch.stack([r.lo, r.hi, low, span, self.e.amax(0), eye])
        self.colors = torch.zeros(12,3,device="cuda")
        for face in self.room.face.unique():
            self.colors[face] = self.rho[self.room.face==face][0]
        self.faces = r.face.int()
        self.lut = r.lut.int()
        axis = (torch.arange(SIZE,device="cuda")+.5)/SIZE
        y,x = torch.meshgrid(1-axis,axis,indexing="ij")
        self.camera = torch.stack([x,y,torch.full_like(x,1e-6)],-1)
        self.base = r.camera(SIZE).int()

    def classic(self, spp, offset=0):
        start = clock()
        samples = torch.empty(BATCH,SIZE,SIZE,3,device="cuda")
        first = torch.empty_like(self.base)
        accum = torch.zeros_like(self.camera)
        for j in range(0,spp,BATCH):
            launch(kernels["trace_paths"], BATCH*PIXELS//256, self.camera,
                   self.scene,self.colors,samples,first,PIXELS,j+offset,DEPTH)
            accum += samples.sum(0)
        linear = accum/spp
        image = display(linear)
        elapsed = clock()-start
        assert torch.equal(first, self.faces[self.base])
        return image,linear,dict(total_ms=elapsed)

    def prepare(self, factor):
        p = self.room.count*factor**2
        assert p*SPP < 2**31
        rho = self.rho.repeat_interleave(factor**2,dim=0)[None]
        e = self.e.repeat_interleave(factor**2,dim=0)[None]
        view = torch.empty_like(self.base)
        launch(kernels["refine_view"],PIXELS//256,self.camera,self.scene,self.lut,view,factor)
        hits = torch.empty(p,SPP,device="cuda",dtype=torch.int32)
        missed = torch.zeros(1,device="cuda",dtype=torch.int32)
        launch(kernels["links"],p,self.room.pos,self.room.normal,self.faces,self.lut,
               self.scene,sobol,hits,missed,factor,SPP,self.seed)
        def transport(x):
            assert x.is_contiguous()
            y = torch.empty_like(x)
            launch(kernels["gather_light"],p,hits,x,y,SPP)
            return y
        direct = rho*transport(e)
        return transport,rho,direct,e,view,missed,hits

    def nept(self, factor, check=False):
        start = clock()
        transport,rho,direct,e,view,missed,hits = self.prepare(factor)
        p = hits.shape[0]
        setup = clock()
        light = list(iterate(transport,rho,direct,model,4))[-1]
        solved = clock()
        linear = (e+light)[0,view]
        image = display(linear)
        end = clock()
        assert torch.equal(view//(factor**2), self.base)
        assert missed.item() < 1e-5*p*SPP
        if check:
            assert hits.max().item()<p
            torch.testing.assert_close(transport(torch.ones_like(e)), torch.ones_like(e))
            if factor==1:
                f = torch.zeros(p,p+1,device="cuda")
                f.scatter_add_(1,hits.long()+1,torch.ones_like(hits,dtype=torch.float))
                f = torch.nn.functional.normalize(f[:,1:],p=1,dim=1)[None]
                dense = list(iterate(f,rho,rho*torch.bmm(f,e),model,4))[-1]
                torch.testing.assert_close(dense,light,atol=2e-5,rtol=2e-5)
        return image,linear,dict(total_ms=end-start,setup_ms=setup-start,solve_ms=solved-setup,
                                 display_ms=end-solved,misses=missed.item(),patches=p)


@torch.no_grad()
def run(seed, name):
    scene = Scene(seed)
    out = OUT/name
    out.mkdir(exist_ok=True,parents=True)
    scene.classic(64)
    scene.nept(1,True)
    # Disjoint path indices from the measured classic renders.
    image,ref,_ = scene.classic(8192,offset=4096)
    assert torch.isfinite(ref).all() and ref.min()>=0
    Image.fromarray(image).save(out/"reference.png")
    mask = scene.e[scene.base][:,:,0]==0
    rows = {}
    def measure(key, func):
        trials=[]
        for _ in range(REPEATS):
            im, linear, stats = func()
            assert torch.isfinite(linear).all() and linear.min()>=0
            trials.append(stats)
        Image.fromarray(im).save(out/(key+".png"))
        err = (linear[mask]-ref[mask]).norm()/ref[mask].norm()
        rows[key] = dict(trials=trials, error_percent=100*err.item(),
                         median_ms=median(t["total_ms"] for t in trials))
        print(name,key,round(rows[key]["median_ms"],2),"ms",round(100*err.item(),3),
              "%",stats,flush=True)
        (out/"timings.json").write_text(json.dumps(rows,indent=2))
    for spp in (8,64,512,2048):
        measure(f"pt_{spp}",lambda:scene.classic(spp))
    for factor in (1,4,8,16):
        scene.nept(factor, True)
        measure(f"nept_{9*factor}",lambda:scene.nept(factor))


def initialize():
    global model,kernels,sobol
    model = NePT().cuda().eval()
    model.load_state_dict(torch.load(ROOT/"runs/2026-12-25-001/results/nept.pt",
                                    weights_only=True,map_location="cuda"))
    code = (ROOT/"classic.cu").read_text()+"\n"+(ROOT/"refine.cu").read_text()
    kernels = {k:torch.cuda._compile_kernel(code,k) for k in
               ["trace_paths","refine_view","links","gather_light"]}
    sobol = torch.quasirandom.SobolEngine(4,scramble=True,seed=123).draw(SPP).cuda().contiguous()


if __name__=="__main__":
    initialize()
    for seed,name in [(10138,"results"),(80722,"validation")]:
        run(seed,name)

"""Cornell material scene. Run with --quick for a small lighting preview."""
import argparse
import json

import torch
from PIL import Image

from controls import controls, network
from layouts import geometry
from resolution import ROOT, clock, launch
from solver import iterate

BOXES = [((1,0,4),(4,4,7)), ((5,0,5),(8,2,8))]
SPHERES = [
    (2.5/9,4/9+.148,5.5/9,.148),  # satin gold
    (6.5/9,2/9+.144,6.5/9,.144),  # blue metal
    (.518,.166,.241,.166),        # silver mirror
    (.194,.086,.232,.086),        # copper
]


def check_geometry(spheres=SPHERES):
    import math
    for i,(*p,r) in enumerate(spheres):
        assert min(*p,*(1-v for v in p)) >= r-1e-7
        for *q,s in spheres[:i]:
            assert math.dist(p,q)>=r+s-1e-7
        for lo,hi in BOXES:
            closest=[min(b/9,max(a/9,x)) for a,b,x in zip(lo,hi,p)]
            assert math.dist(p,closest)>=r-1e-7


def display_rgb(im):
    # Common filmic display transform. All accuracy measurements use linear RGB.
    x=im.clamp_min(0)*.88
    y=(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14)).clamp(0,1)
    return (y.pow(1/2.2)*255).round().byte()


def display(im):
    return Image.fromarray(display_rgb(im).cpu().numpy())


class Cornell:
    def __init__(self,factor,spp):
        check_geometry()
        sources=["classic.cu","refine.cu","cornell.cu","cornell_view.cu"]
        code="#define BOX_COUNT 2\n"+"\n".join((ROOT/f).read_text() for f in sources)
        self.kernels={k:torch.cuda._compile_kernel(code,k) for k in
                      ["build_material_links","gather_material","material_view"]}
        self.factor,self.spp=factor,spp
        self.geom=geometry(BOXES)
        self.p=self.geom.count*factor**2
        assert self.p*spp < 2**31
        bounds=torch.tensor(BOXES,dtype=torch.float32,device="cuda").reshape(-1,3)/9
        light=torch.tensor([[3/9,1,2/9],[3/9,0,4/9],[10.,9.45,8.7],[.5,.57,-1.0]],
                           device="cuda")
        self.scene=torch.cat([bounds[:2],light,bounds[2:]])
        self.balls=torch.tensor(SPHERES,dtype=torch.float32,device="cuda")
        self.samples=torch.quasirandom.SobolEngine(4,scramble=True,seed=123).draw(spp).cuda().contiguous()
        self.sequence=torch.quasirandom.SobolEngine(4,scramble=True,seed=842).draw(8192).cuda().contiguous()

    def setup(self):
        self.hits=torch.empty((self.p,self.spp),dtype=torch.int32,device="cuda")
        self.weights=torch.empty((self.p,self.spp,4),dtype=torch.uint8,device="cuda")
        self.rho=torch.empty((1,self.p,3),device="cuda")
        self.e=torch.empty_like(self.rho)
        self.missed=torch.zeros(1,dtype=torch.int32,device="cuda")
        self.rebuild()

    def rebuild(self):
        """Retrace diffuse links through the current sphere poses in place."""
        g=self.geom
        self.missed.zero_()
        launch(self.kernels["build_material_links"],self.p,g.pos,g.normal,g.face,g.lut,
               self.scene,self.balls,self.samples,self.hits,self.weights,self.rho,self.e,
               self.factor,self.spp,self.missed)

    def transport(self,x):
        assert x.is_contiguous()
        out=torch.empty_like(x)
        launch(self.kernels["gather_material"],self.p,self.hits,self.weights,x,out,self.spp)
        return out

    def solve(self,method,steps):
        for x in iterate(lambda x:self.transport(self.e+x),self.rho,
                         torch.zeros_like(self.e),method,steps):
            pass
        # Cache diffuse incident lighting divided by pi for per-pixel texturing.
        return x/self.rho

    def render(self,size,spp,cache=None):
        classic=cache is None
        if classic:
            cache=self.rho
        out=torch.zeros(size,size,3,device="cuda")
        assert 0<spp<=len(self.sequence)
        for j in range(0,spp,8):
            launch(self.kernels["material_view"],(size*size+255)//256,
                   self.scene,self.balls,self.geom.lut,cache,out,
                   self.sequence,self.factor,size,j,min(spp-j,8),int(classic))
        return out/spp


@torch.no_grad()
def main(quick):
    factor,links,pixels,view_spp,ref_spp=(8,1024,384,32,128) if quick else (16,4096,768,2048,8192)
    out=ROOT/"cornell"/("preview" if quick else "quality")
    out.mkdir(parents=True,exist_ok=True)
    methods=controls(network())
    s=Cornell(factor,links)
    t=clock()
    s.setup()
    setup=clock()-t
    print("setup",setup,"ms",s.p,"patches",s.missed.item(),"missed",flush=True)
    assert s.missed.item()<1e-5*s.p*links
    assert s.hits.max()<s.p and s.hits.min()>=0
    assert (s.rho>0).all() and s.rho.max()<1
    assert (s.e[0,:,0]>0).sum()==12*factor**2
    white=s.transport(torch.ones_like(s.e))
    assert white.min()>=0 and white.max()<=1.00001
    meta=dict(pixels=pixels,wall=9*factor,patches=s.p,links=links,view_spp=view_spp,
              reference_spp=ref_spp,misses=s.missed.item(),setup_ms=setup)
    # Warm up the update network and both branches of the view kernel.
    s.render(64,2,s.solve(methods["nept"],1))
    s.render(64,2)
    jobs=[("nept",6),("frozen",6),("nept",12)]
    renders={}
    for name,k in jobs:
        label=f"{name}_{k}"
        t=clock()
        cache=s.solve(methods[name],k)
        mid=clock()
        im=s.render(pixels,view_spp,cache)
        image=display(im)
        end=clock()
        assert torch.isfinite(im).all() and im.min()>=0
        image.save(out/(label+".png"))
        renders[label]=im
        meta[label]=dict(solve_ms=mid-t,view_ms=end-mid,total_ms=setup+end-t)
        print(label,meta[label],flush=True)
    t=clock()
    ref=s.render(pixels,ref_spp)
    image=display(ref)
    meta["classic_ms"]=clock()-t
    assert torch.isfinite(ref).all() and ref.min()>=0
    image.save(out/"classic.png")
    mask=ref.amax(-1)<8
    for label,im in renders.items():
        meta[label]["error_pct"]=100*((im-ref)[mask].norm()/ref[mask].norm()).item()
    (out/"run.json").write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--quick",action="store_true")
    main(parser.parse_args().quick)

"""Unseen orbital departure bay. Same transport grid and frozen neural policies as HD."""
from functools import lru_cache
import math

import torch
from PIL import Image

from adaptive import FULL_HD, camera
from cornell import Cornell, ROOT, display_rgb, network
from layouts import geometry
from moving_objects import N, solve
from selective import PathIndex
from shape_runtime import score_source

OUT = ROOT / "orbital_results"
STRUCTURE = [
    ((0,0,1),(2,1,8)), ((7,0,1),(9,1,8)), # side catwalks
    ((1,1,4),(2,7,5)), ((7,1,4),(8,7,5)), # gantry uprights
    ((1,7,4),(8,8,5)), ((0,0,8),(9,1,9)), # overhead beam and rear sill
    ((0,5,7),(1,9,8)), ((8,5,7),(9,9,8)), # returns at the port
]
BOUNDS = ((.391,.16,.609,.33),(.273,.60,.493,.79),
          (.391,.16,.609,.33),(.59,.58,.804,.797))


def flight(i, mode="all"):
    angle = 2*math.pi*(i%N)/N
    x,z = .5+.106*math.sin(angle),.244+.061*math.cos(angle)
    return [(x,.248,z,.174),
            (.383-.103*math.cos(angle),.486,.70+.068*math.sin(angle),.116),
            (x,.281,z,.098),
            (.694+.09*math.sin(2*angle),.563,.706-.064*math.cos(angle),.085)]


@lru_cache(None)
def kernel(name, policy="baseline", gain=1., cached=False, panels=False):
    code = f"#define BOX_COUNT {len(STRUCTURE)}\n#define ORBITAL 1\n"
    if cached:
        code += "#define STATIC_CAMERA 1\n"
    if panels:
        code += "#define MATERIAL_TAGS 1\n"
    files = ["classic.cu","refine.cu","cornell.cu","orbital.cu"]
    if name in ("index_paths","affected_cells","tile_links"):
        files.extend(["selective.cu","selective_tile.cu"])
    elif name not in ("build_material_links","gather_material"):
        files.extend(["cornell_view.cu","adaptive.cu"])
        if name in ("trace_queue","pack_rgb","queue_pixels"):
            files.append("hd_camera.cu")
        elif name=="build_footprints":
            files.append("static_camera.cu")
        elif name in ("plan_view","sample_view","resolve_view"):
            code += score_source(policy,gain)+"\n"
            files.append("reconstruct.cu")
    code += "\n".join((ROOT/f).read_text() for f in files)
    return torch.cuda._compile_kernel(code,name)


def panel_kernel(name,*args,**kwargs):
    return kernel(name,*args,**kwargs,panels=name=="plan_view")


class Bay(Cornell):
    def __init__(self, factor=8, spp=1024):
        self.kernels = {k:kernel(k) for k in ("build_material_links","gather_material")}
        self.factor, self.spp = factor,spp
        self.geom = geometry(STRUCTURE)
        self.p = self.geom.count*factor**2
        bounds = torch.tensor(STRUCTURE,dtype=torch.float32,device="cuda").reshape(-1,3)/9
        data = torch.tensor([[3/9,1,2/9],[3/9,0,4/9],[11.5,7.4,4.6],[.50,.53,-.85]],device="cuda")
        self.scene = torch.cat([bounds[:2],data,bounds[2:]])
        self.balls = torch.tensor(flight(0),device="cuda",dtype=torch.float32)
        self.samples = torch.quasirandom.SobolEngine(4,scramble=True,seed=9201).draw(spp).cuda()
        self.sequence = torch.quasirandom.SobolEngine(4,scramble=True,seed=9202).draw(8192).cuda()

    def index(self):
        kernels = {k:kernel(k) for k in ("index_paths","affected_cells","tile_links")}
        return PathIndex(self,kernels,[0,1,2,3],bounds=BOUNDS)

    def lamp(self):
        # Separate static emissive panels and the moving ceiling strip.
        f = self.factor
        z = (self.geom.pos[:,2]*9).floor().repeat_interleave(f*f)*f
        z = z+(torch.arange(self.p,device="cuda")//f)%f
        ceiling = (self.geom.face==3).repeat_interleave(f*f)
        x = self.geom.pos[:,0].repeat_interleave(f*f)
        color = (ceiling & (x>1/3) & (x<2/3))[:,None]*self.scene[4]
        def moving(pos):
            a = f*(2+pos/16)
            return (color*((z+1-a).clamp(0,1)-(z+1-a-4*f).clamp(0,1))[:,None])[None]
        fixed = self.e-moving(0.)
        assert fixed.min().item()>=-1e-6
        return lambda pos: fixed+moving(pos)


@torch.no_grad()
def preview():
    OUT.mkdir(exist_ok=True)
    s = Bay()
    s.setup()
    print(s.p,"patches",s.missed.item(),"missed",flush=True)
    lamp = s.lamp()
    x = list(solve(s.transport,s.rho,lamp(0.),network(),24))[-1]
    view = camera(s,kernel("adaptive_view"),32)
    image = display_rgb(view(FULL_HD,256,x/s.rho))
    Image.fromarray(image.cpu().numpy()).save(OUT/"preview.png")


if __name__=="__main__":
    preview()

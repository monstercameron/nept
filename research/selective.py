"""GPU-resident link invalidation for moving spheres on fixed horizontal supports."""
import torch
from cornell import ROOT, launch

# Broad bounds on possible sphere centers in x,z. No trajectory or future frames
# are stored. A transition outside these bounds takes the full retrace path.
BOUNDS=((.112,.445,.444,.777),(.556,.556,.888,.888),
        (.42,.17,.83,.31),(.09,.10,.41,.36))


def compile_index():
    code="#define BOX_COUNT 2\n"+"\n".join((ROOT/f).read_text() for f in
            ("classic.cu","refine.cu","cornell.cu","selective.cu","selective_tile.cu"))
    return {k:torch.cuda._compile_kernel(code,k) for k in
            ("index_paths","affected_cells","candidate_list","selective_links","tile_links")}


class PathIndex:
    """The room, samples and diffuse patches must remain fixed for this index."""
    def __init__(self,s,kernels,moving,*,tiled=True,bounds=BOUNDS):
        if not moving or len(set(moving))!=len(moving) or not set(moving)<=set(range(4)):
            raise ValueError("Expected distinct sphere indices from 0 through 3")
        if s.spp%32 or s.hits.numel()>2**31-1:
            raise ValueError("Use a multiple of 32 samples and 32-bit path indices")
        self.s,self.k=s,kernels
        self.count=len(moving)
        self.anchor=s.balls.clone()
        self.prev=s.balls.clone()
        self.fixed=s.balls.clone()
        self.fixed[list(moving)]=torch.tensor([10.,10.,10.,0.],device="cuda")
        self.moving=torch.tensor(moving,dtype=torch.int32,device="cuda")
        self.areas=torch.tensor([bounds[j] for j in moving],device="cuda")
        self.words=s.hits.numel()//32
        def ints(*shape):
            return torch.empty(shape,dtype=torch.int32,device="cuda")
        self.masks=ints(self.count*16,self.words)
        self.cells=ints(9)
        self.queue=None if tiled else ints(s.hits.numel())
        self.size=ints(1)
        self.bytes=sum(x.numel()*x.element_size() for x in vars(self).values()
                       if isinstance(x,torch.Tensor))
        g=s.geom
        launch(self.k["index_paths"],s.p,g.pos,g.normal,g.face,s.scene,self.fixed,
               self.anchor,s.samples,self.areas,self.moving,self.masks,self.count,s.factor,s.spp)

    def update(self, *, scheduled=None):
        s=self.s
        g=s.geom
        self.size.zero_()
        s.missed.zero_()
        launch(self.k["affected_cells"],1,self.prev,s.balls,self.anchor,self.areas,
               self.moving,self.count,self.cells)
        args=[g.pos,g.normal,g.face,g.lut,s.scene,s.balls,s.samples,s.hits,s.weights,
              s.factor,s.spp,s.missed]
        if self.queue is None:
            blocks=(self.words+31)//32
            extra=[]
            tile=self.k["tile_links"]
            if scheduled is not None:
                tile,schedule,phase=scheduled
                if (s.spp!=1024 or schedule.ndim!=2 or
                        schedule.shape[1]!=(s.p+schedule.shape[0]-1)//schedule.shape[0]):
                    raise ValueError("Each scheduled tile must be one 1024-link patch")
                blocks=schedule.shape[1]
                extra=[schedule,phase]
            tile(grid=(blocks,1,1),block=(128,1,1),
                 args=args+[self.masks,self.cells,self.size,self.words]+extra)
        else:
            launch(self.k["candidate_list"],(self.words+255)//256,self.masks,self.cells,
                   self.queue,self.size,self.words)
            launch(self.k["selective_links"],min(4096,(s.hits.numel()+255)//256),
                   *args,self.queue,self.size,self.cells)
        self.prev.copy_(s.balls)

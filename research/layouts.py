"""Grid-aligned multi-object geometry compatible with both existing tracers."""
from types import SimpleNamespace
import numpy as np
import torch

import resolution as res

PLINTHS = [
    ((1,0,1),(3,3,3)),
    ((6,0,2),(8,2,3)),
    ((1,0,6),(3,5,8)),
    ((4,0,6),(6,3,8)),
]
PARTITION = [
    ((0,0,4),(3,8,5)),
    ((6,0,4),(9,8,5)),
    ((3,6,4),(6,8,5)),
]
LAYOUTS = {"gallery":PLINTHS, "doorway":PLINTHS+PARTITION}


def geometry(boxes):
    """Emit one square per exposed solid-air interface, skipping buried faces."""
    solid = np.zeros((9,9,9),dtype=int)
    for i,(lo,hi) in enumerate(boxes,1):
        cells = tuple(slice(a,b) for a,b in zip(lo,hi))
        assert np.all(solid[cells]==0)
        solid[cells]=i
    lut = np.full((6*(len(boxes)+1),9,9),-1,dtype=np.int32)
    centers,normals,faces = [],[],[]
    for p in np.argwhere(solid==0):
        for axis in range(3):
            for sign in (-1,1):
                d = np.zeros(3,dtype=int)
                d[axis]=sign
                q = p+d
                if q[axis]<0 or q[axis]>=9:
                    obj = 0
                else:
                    obj = solid[tuple(q)]
                    if not obj:
                        continue
                face = 6*obj+axis*2+int((sign>0) != bool(obj))
                index = (face,p[(axis+1)%3],p[(axis+2)%3])
                assert lut[index] == -1
                lut[index]=len(faces)
                faces.append(face)
                centers.append((p+.5+.5*d)/9.)
                normals.append(-d)
    assert np.all(np.sum(normals,axis=0)==0)
    def gpu(x,dt):
        return torch.as_tensor(np.asarray(x),dtype=dt,device="cuda")
    return SimpleNamespace(count=len(faces),pos=gpu(centers,torch.float32),
        normal=gpu(normals,torch.float32),face=gpu(faces,torch.int32),
        lut=gpu(lut,torch.int32))


def configure(layout):
    n = len(LAYOUTS[layout]) if layout!="simple" else 1
    code = f"#define BOX_COUNT {n}\n" + (res.ROOT/"classic.cu").read_text()+"\n"+(res.ROOT/"refine.cu").read_text()
    res.kernels = {k:torch.cuda._compile_kernel(code,k) for k in
                   ["trace_paths","refine_view","links","gather_light"]}


class LayoutScene(res.Scene):
    def __init__(self,seed,layout):
        super().__init__(seed)
        if layout=="simple":
            return
        boxes = LAYOUTS[layout]
        self.room = geometry(boxes)
        self.faces = self.room.face
        self.lut = self.room.lut
        bounds = torch.tensor(boxes,dtype=torch.float32,device="cuda").reshape(-1,3)/9
        self.scene = torch.cat([bounds[:2],self.scene[2:6],bounds[2:]])
        self.colors = torch.cat([self.colors[:6],self.colors[6:7].expand(6*len(boxes),3)])
        self.rho = self.colors[self.faces]
        self.e = torch.zeros_like(self.rho)
        lamp = self.scene[2]
        center = self.room.pos
        mask = ((self.faces==3)&(center[:,0]>lamp[0])&(center[:,0]<lamp[0]+self.scene[3,0])&
                (center[:,2]>lamp[2])&(center[:,2]<lamp[2]+self.scene[3,2]))
        assert mask.sum()==9
        self.e[mask]=self.scene[4]
        self.base = torch.empty_like(self.base)
        res.launch(res.kernels["refine_view"],res.PIXELS//256,self.camera,self.scene,
                   self.lut,self.base,1)
        assert self.base.min()>=0
        # Independent NumPy slab check of camera hits, including occlusion order.
        p = self.camera.cpu().numpy().astype(np.float64)
        d = p-self.scene[5].cpu().numpy()
        t = np.where(d>0,(1-p)/d,-p/d)
        nearest = t.min(-1)
        obj = np.zeros_like(nearest,dtype=int)
        for i,(lo,hi) in enumerate(boxes,1):
            a,b=(np.array(lo)/9-p)/d,(np.array(hi)/9-p)/d
            near,far=np.minimum(a,b).max(-1),np.maximum(a,b).min(-1)
            hit=(near>0)&(near<far)&(near<nearest)
            nearest[hit]=near[hit]
            obj[hit]=i
        assert np.array_equal(obj,self.faces[self.base].cpu().numpy()//6)

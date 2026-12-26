"""Differentiable counterpart of the two-sample display resolve, in display RGB."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DATA=Path(__file__).resolve().parents[2]/".research/range-quality"

def build_net(hidden, directional=False):
    a,b=hidden
    return nn.Sequential(nn.Linear(12,a),nn.ReLU(),nn.Linear(a,b),nn.ReLU(),
                         nn.Linear(b,4 if directional else 2),nn.Sigmoid())

def inputs(tag,reference,clips=None,device="cuda"):
    src=DATA/tag
    info=json.loads((src/"capture.json").read_text())
    ref=json.loads((DATA/reference/"capture.json").read_text())
    size=tuple(info[k] for k in ("frames","height","width"))
    assert size==tuple(ref[k] for k in ("frames","height","width"))
    if clips is None:
        clips=sorted(p.stem for p in src.glob("*.bin"))
    assert len(clips)>0
    # Keep all training sequences on device. A sample has 12 bytes of shader
    # inputs, three target bytes and one padding byte for aligned gathers.
    packed=torch.empty((len(clips),*size,16),device=device,dtype=torch.uint8)
    for i,name in enumerate(clips):
        x=np.fromfile(src/(name+".bin"),np.uint8).reshape(*size,12)
        y=np.fromfile(DATA/reference/(name+".rgb"),np.uint8).reshape(*size,3)
        a=np.zeros((*size,16),np.uint8)
        a[...,:12]=x
        a[...,12:15]=y
        packed[i].copy_(torch.from_numpy(a))
    return packed

def tile_sampler(data,steps,count,side):
    clips,frames,height,width,_=data.shape
    grid=torch.arange(side+2,device=data.device)
    local=grid[:,None]*width+grid[None,:]
    offsets=torch.arange(steps,device=data.device)[:,None,None,None]*height*width+local
    stride=height*width
    def sample():
        def rand(n):
            return torch.randint(n,(count,),device=data.device)
        starts=((rand(clips)*frames+rand(frames-steps+1))*stride
                +rand(height-side-1)*width+rand(width-side-1))
        ids=offsets+starts[:,None,None]
        return data.view(-1,16)[ids]
    return sample

def luma(y):
    return y[...,0]*.2126+y[...,1]*.7152+y[...,2]*.0722

def project(src,grid):
    return F.grid_sample(src.permute(0,3,1,2),grid,mode="bilinear",padding_mode="border",
                         align_corners=False).permute(0,2,3,1)

def prepare(packed,sharp=True,directional=False):
    # One-pixel border gives exact cross neighbors even along the training crop.
    core=packed[:,:,1:-1,1:-1]
    rgb=packed[...,:3].float()/255.
    now=rgb[:,:,1:-1,1:-1]
    left=rgb[:,:,1:-1,:-2]
    right=rgb[:,:,1:-1,2:]
    top=rgb[:,:,:-2,1:-1]
    bottom=rgb[:,:,2:,1:-1]
    avg=(left+right+top+bottom)*.25
    lo=torch.minimum(torch.minimum(left,right),torch.minimum(top,bottom)).minimum(now)
    hi=torch.maximum(torch.maximum(left,right),torch.maximum(top,bottom)).maximum(now)
    target=core[...,12:15].float()/255.
    motion=core[...,4:8].contiguous().view(torch.float16).float()
    speed=motion.norm(dim=-1)
    subpixel=core[...,3].float()/255.
    valid,impulse,gloss,receiver=(core[...,8:12].float()/255.).unbind(-1)
    _,_,h,w,_=now.shape
    sx,sy=motion.unbind(-1)
    px=sx+torch.arange(w,device=motion.device)
    py=sy+torch.arange(h,device=motion.device)[:,None]
    valid=(valid>.5)&(px>=0)&(px<=w-1)&(py>=0)&(py<=h-1)
    moving=speed>=.003
    # Match sharpHistory. Sampling in normalized coordinates uses pixel centers.
    def normalized(x,y):
        return torch.stack(((x+.5)*(2./w)-1.,(y+.5)*(2./h)-1.),dim=-1)
    t=motion-motion.floor()
    u=1.-t
    first=-.5*t*u*u
    last=-.5*u*t*t
    if sharp:
        shift=t.square()*(2.5-1.5*t)/(1.-first-last)
        base_x=px.floor()
        base_y=py.floor()
        x=base_x+shift[...,0]
        y=base_y+shift[...,1]
        grids=[normalized(x,y),normalized(base_x-1,y),normalized(base_x+2,y),
               normalized(x,base_y-1),normalized(x,base_y+2)]
        lobes=[first[...,0],last[...,0],first[...,1],last[...,1]]
    else:
        grids=[normalized(px,py)]
        lobes=[]
    light=luma(now)
    low=luma(lo)
    high=luma(hi)
    static=torch.stack([3.*subpixel,5.*(light-luma(avg)).abs(),2.*(high-low),light,
                        speed*.2,(4.*t*u).mean(-1),gloss,receiver],-1).clamp(0,1)
    corrections=[]
    if directional:
        # Reconstruct the two unsampled quadrants. The near sample on the
        # east and south neighbors is A, while west and north contribute B.
        d=(packed[...,3].float()-128.)/127.
        dc=d[:,:,1:-1,1:-1]
        dw,de=d[:,:,1:-1,:-2],d[:,:,1:-1,2:]
        dn,ds=d[:,:,:-2,1:-1],d[:,:,2:,1:-1]
        e=right+.5*de[...,None]
        n=top-.5*dn[...,None]
        w=left-.5*dw[...,None]
        s=bottom+.5*ds[...,None]
        shift=(de+ds-dw-dn)*.125
        diff=light-luma(avg)
        c0,c1=luma(e-n).abs(),luma(w-s).abs()
        weight0=(1.-4.*c0).clamp(0.,1.)
        weight1=(1.-4.*c1).clamp(0.,1.)
        ridge=((.5*(e+n)-now)*weight0[...,None]+(.5*(w+s)-now)*weight1[...,None])*.5
        direction=luma(left+top-right-bottom)
        coherence=(c0+c1)/(.08+2.*(high-low))
        static=torch.stack([3.*dc.abs(),5.*diff.abs(),2.*(high-low),light,
                            speed*.2,(4.*t*u).mean(-1),.5+6.*diff.sign()*shift,
                            .5+dc.sign()*direction],-1).clamp(0.,1.)
        corrections=[shift[...,None],ridge.clamp(-.26,.26),coherence]
    rows=(now,avg,lo,hi,static,valid,impulse,moving,*grids,*lobes,*corrections)
    return [tuple(parts) for parts in zip(*[v.unbind(0) for v in rows])],target

def resolve(model,rows,sharp=True,directional=False):
    out=[]
    prev=torch.cat((rows[0][0],torch.zeros_like(rows[0][0][...,:1])),dim=-1)
    for i,(now,avg,lo,hi,static,valid,impulse,moving,grid,*rest) in enumerate(rows):
        lookup=project(prev,grid)
        rgb=lookup[...,:3]
        if sharp:
            center=rgb
            for sample,lobe in zip(rest[:4],rest[4:]):
                rgb=rgb+(project(prev[...,:3],sample)-center)*lobe[...,None]
        rgb=rgb.clamp(0,1)
        old=torch.where(moving[...,None],rgb,prev[...,:3])
        count=torch.where(moving,lookup[...,3],prev[...,3])
        error=(luma(old)-static[...,3]).abs()
        valid=valid&((impulse<.25)|((impulse<.75)&(error<=.045)))
        if i==0:
            valid=torch.zeros_like(valid)
        limited=old.maximum(lo-.015).minimum(hi+.015)
        history=torch.where(moving[...,None],limited,old)
        history=torch.where(valid[...,None],history,now)
        count=torch.where(valid,count,0.)
        features=torch.cat((static,torch.stack([
            4.*(luma(history)-static[...,3]).abs(),
            4.*(luma(history)-luma(avg)).abs(),
            rest[-1] if directional else 5.*(luma(history)-luma(old)).abs()*valid,
            count*.125],-1).clamp(0.,1.)),dim=-1)
        coeff=model(features)
        # Learn both reconstruction width and feedback. A bounded residual avoids
        # extrapolating an isolated spark beyond the support of its neighborhood.
        spatial=now+(avg-now).clamp(-.26,.26)*(coeff[...,0:1]-.25)
        if directional:
            shift,ridge,_=rest[-3:]
            spatial=spatial+ridge*(coeff[...,2:3]-.2)+shift*(coeff[...,3:4]*2.-.6)
        spatial=spatial.clamp(0.,1.)
        retention=torch.where(moving,coeff[...,1]*.96,.978)
        weight=torch.minimum(retention,count/(count+1.))
        color=torch.lerp(spatial,history,weight[...,None])
        out.append(color)
        prev=torch.cat((color,(count+1.).clamp_max(48.)[...,None]),dim=-1)
    return torch.stack(out)

def objective(output,target,time_weight,edge_weight,detail_weight=0.):
    error=output-target
    delta=luma(error)
    def robust(x):
        return ((x.square()+.00004).sqrt()+2.*x.square()).mean()
    edge=(robust(delta.diff(dim=3))+robust(delta.diff(dim=2)))*.5
    temporal=robust(delta.diff(dim=0))
    loss=robust(error)+edge_weight*edge+time_weight*temporal
    if detail_weight:
        # Compare contrast in small blocks. Matching only a global gradient
        # average could reward flicker in one area for blur in another.
        def contrast(x):
            y=luma(x).flatten(0,1).unsqueeze(1)
            dx=y.diff(dim=3).abs()
            dy=y.diff(dim=2).abs()
            return (F.avg_pool2d(dx,(4,3),4),F.avg_pool2d(dy,(3,4),4))
        energy=sum(robust(a-b) for a,b in zip(contrast(output),contrast(target)))*.5
        loss=loss+detail_weight*energy
    return 100.*loss

@torch.no_grad()
def checkpoint(model,config,step):
    fixtures=torch.arange(12*16,device=next(model.parameters()).device).reshape(-1,12)
    x=((fixtures*89)%193).float()/193.
    # Training may use tensor cores. WGSL fixture values must use full FP32.
    import copy
    full=copy.deepcopy(model).cpu()
    extra=dict(gates=True,directional=True) if config.get("directional") else {}
    return dict(**extra,hidden=config["hidden"],steps=step,seed=config["seed"],sharp=config["sharp"],
                weights=torch.cat([p.flatten() for p in model.parameters()]).tolist(),
                inputs=x.tolist(),outputs=full(x.cpu()).tolist())

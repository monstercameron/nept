"""Linked native reflection samples and differentiable WGSL recurrence."""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/".research/range-quality"
NETS=DATA/"reflection-models"

def build(hidden):
    a,b=hidden
    return nn.Sequential(nn.Linear(12,a),nn.ReLU(),nn.Linear(a,b),nn.ReLU(),nn.Linear(b,4),nn.Softmax(dim=-1))

def restore(path,device="cuda"):
    obj=json.loads(Path(path).read_text())
    checkpoint=obj.get("room",obj)
    model=build(checkpoint.get("hidden",[16,8]))
    weights=torch.tensor(checkpoint["weights"])
    assert weights.numel()==sum(p.numel() for p in model.parameters())
    nn.utils.vector_to_parameters(weights,model.parameters())
    return model.to(device).eval(),checkpoint.get("robust",False)

class Tracks:
    def __init__(self,tag,names=None,device="cuda"):
        src=DATA/tag
        info=json.loads((src/"capture.json").read_text())
        pixels=info['width']*info['height']
        clips=names or sorted(p.stem for p in src.glob("*.bin"))
        lengths={k:json.loads((src/(k+".bin.json")).read_text()) for k in clips}
        if not all(len(v)==info["frames"] for v in lengths.values()):
            raise ValueError("Truncated frame counts in "+tag)
        self.n=sum(sum(v) for v in lengths.values())
        if not 0<self.n<2**31-1:
            raise ValueError("Invalid track count")
        # A positive link points to a matching ray in the previous frame.
        # Zero means the stored history is valid but no predecessor was captured.
        # -1 means invalid history. Row zero pads truncated sequences.
        self.rows=torch.empty((self.n+1,20),device=device,dtype=torch.float16)
        self.links=torch.empty(self.n+1,device=device,dtype=torch.int32)
        self.rows[0].zero_()
        self.links[0]=-1
        dest=1
        for clip,counts in lengths.items():
            n=sum(counts)
            source=np.memmap(src/(clip+".bin"),dtype="<u4",mode="r",shape=(n,12))
            key=np.zeros(pixels+1,dtype=np.int32)
            link=np.empty(n,dtype=np.int32)
            cursor=0
            for count in counts:
                ids=slice(cursor,cursor+count)
                prior=source[ids,11]
                link[ids]=np.where(prior==0,-1,key[prior])
                key.fill(0)
                key[source[ids,10]]=np.arange(dest+cursor,dest+cursor+count,dtype=np.int32)
                cursor+=count
            v=np.ascontiguousarray(source[:,:10].view("<f2"))
            if not np.isfinite(v).all() or np.any(v[:,19]<=0):
                raise ValueError("Invalid reflection data "+clip)
            self.rows[dest:dest+n].copy_(torch.from_numpy(v))
            self.links[dest:dest+n].copy_(torch.from_numpy(link))
            dest+=n

    def sample(self,steps,batch):
        at=torch.randint(1,self.n+1,(batch,),device=self.rows.device,dtype=torch.int32)
        track=[]
        priors=[]
        for _ in range(steps):
            track.append(at)
            back=self.links.index_select(0,at)
            priors.append(back)
            at=back.clamp_min(0)
        cells=torch.stack(track[::-1])
        links=torch.stack(priors[::-1])
        return self.rows.index_select(0,cells.flatten()).view(steps,batch,20).float(),links

def lum(c):
    return c[...,0]*.2126+c[...,1]*.7152+c[...,2]*.0722

def dist(x,y):
    return torch.linalg.vector_norm(x-y,dim=-1)/(.05+lum(x)+lum(y))

def predict(model,robust,rows,links):
    local=rows[...,4:7]
    fresh=rows[...,:3] if robust else local
    wide=rows[...,8:11]
    signed=rows[...,3]
    sd=rows[...,11]
    valid=links>=0
    rough=signed.abs() if robust else torch.zeros_like(signed)
    static=torch.stack([(signed>0).float(),rough,sd.clamp_max(1),rows[...,15]*.1,
                        valid.float(),lum(wide),dist(fresh,local),dist(local,wide)],dim=-1).clamp_max(4.)
    support=torch.stack([sd,rows[...,19]*.125,rows[...,7]*.1],dim=-1).clamp_max(4.)
    outputs=[]
    for i in range(len(rows)):
        old=rows[i,:,12:15]
        if i>0:
            old=torch.where((links[i]>0)[:,None],outputs[-1],old)
        prev=torch.where(valid[i,:,None],old,wide[i])
        history=dist(prev,local[i]).clamp_max(4.)[:,None]
        coeff=model(torch.cat((static[i],history,support[i]),-1))
        result=(fresh[i]*coeff[:,0:1]+local[i]*coeff[:,1:2]+wide[i]*coeff[:,2:3]+prev*coeff[:,3:4])
        outputs.append(result)
    return torch.stack(outputs)

def average(x,mask):
    return (x*mask).sum()/mask.sum().clamp_min(1.)

def cost(output,rows,links,motion,highlights):
    y=rows[...,16:19]
    # Compression approximates display sensitivity without clipping bright rays.
    # The second term constrains intense reflected light in linear space.
    def compress(c):
        return torch.log1p(c*8.)
    err=compress(output)-compress(y)
    delta=lum(err)
    support=rows[...,19]>0
    pixel=(err.square()+.0001).sqrt().mean(dim=-1)
    hot=(output-y).square().mean(dim=-1)
    local=average(pixel+.40*err.square().mean(dim=-1)+highlights*hot,support)
    valid=links[1:]>0
    dt=average((delta.diff(dim=0).square()+.0001).sqrt(),valid)
    return local+motion*dt

@torch.no_grad()
def evaluate(model,robust,data,unroll,batch=16384,repeats=12):
    reports=[]
    with torch.random.fork_rng(devices=[0]):
        torch.cuda.manual_seed(2270)
        for _ in range(repeats):
            samples,links=data.sample(unroll,batch)
            target=samples[...,16:19]
            rgb=predict(model,robust,samples,links)
            # Only the end of each track counts for absolute error. These
            # endpoints sample the complete frame population uniformly.
            e=(rgb-target)[-1]
            log_err=torch.log1p(rgb*8.)-torch.log1p(target*8.)
            dt=lum(log_err[-1])-lum(log_err[-2])
            metrics=[e.square().mean(),e.abs().mean(),log_err[-1].square().mean(),
                     average(dt.square(),links[-1]>0),lum(e).mean(),
                     average(e.square().mean(-1),samples[-1,:,15]>.1)]
            reports.append(torch.stack(metrics))
    mse,mae,log,dt,bias,moving=torch.stack(reports).mean(0).tolist()
    return dict(rmse=mse**.5,mae=mae,log_rmse=log**.5,temporal=dt**.5,bias=bias,moving=moving**.5)

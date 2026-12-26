"""Train spatial/temporal mixing on physical observations from the Cornell room."""
import argparse
import json
import torch
from torch import nn

from moving_objects import lamp_position
from predict_data import OUT

TEN = OUT.parent/"predict90_results"


def ten_stencil(patches):
    # The lattice repeats every 10 positions. Relabel the four larger groups
    # first, then rotate them across parents so phase sizes differ by at most one.
    cell = torch.arange(64)
    u,v = cell//8,cell%8
    lattice = (3*u+v)%10
    order = torch.bincount(lattice).argsort(descending=True,stable=True)
    label = order.argsort()[lattice]
    d2 = (u[:,None]-u).square()+(v[:,None]-v).square()
    nearest = torch.stack([d2.masked_fill(label!=k,1000).argsort(stable=True)[:,:4]
                           for k in range(10)])
    parent = torch.arange(patches//64)
    phases = (label+4*parent[:,None])%10
    local = (torch.arange(10)[:,None]-4*parent)%10
    neighbors = nearest[local]+64*parent[:,None,None]
    return phases.flatten().cuda(),neighbors.reshape(10,patches,4).cuda()


def stencil(patches, period):
    # Stay within a single flat 8x8 parent. Mirror the stencil at the edge.
    if patches%64 or period not in (2,4,10):
        raise ValueError("Use 8x8 patch blocks and a 2, 4 or 10 frame refresh")
    if period==10:
        return ten_stencil(patches)
    i = torch.arange(patches,device="cuda")
    u,v = (i//8)%8,i%8
    phase = (u+v)%2 if period==2 else 2*(u%2)+v%2
    a,b = torch.where(u==0,i+8,i-8),torch.where(u==7,i-8,i+8)
    c,d = torch.where(v==0,i+1,i-1),torch.where(v==7,i-1,i+1)
    if period==2:
        lookup = torch.stack([a,b,c,d],1)[None].expand(2,-1,-1)
    else:
        tables = []
        for k in range(4):
            x,y = (u%2!=k//2),(v%2!=k%2)
            tables.append(torch.stack([i+x*(j-i)+y*(h-i) for j in (a,b) for h in (c,d)],1))
        lookup = torch.stack(tables)
    return phase,lookup


def make_net():
    return nn.Sequential(nn.Linear(9,16),nn.ReLU(),nn.Linear(16,8),nn.ReLU(),
                         nn.Linear(8,2),nn.Sigmoid())


def features(own,near,spread,base,rho,distance,age,turn,period):
    return torch.stack([own.abs(),near.abs(),spread,(own-near).abs(),
                        base, rho, distance*5,age/period,turn],-1).clamp(-6,6)


def batch(data,period,phase,lookup,n):
    # Each record predicts one withheld color channel from its latest measurement
    # and slopes of physically observed neighbors. No target-frame sample at i.
    light,material,distance,lamp = data
    i = torch.randint(0,light.shape[1],(n,),device="cuda")
    ch = torch.randint(0,3,(n,),device="cuda")
    age = torch.randint(1,period,(n,),device="cuda")
    k = period*torch.randint(1,(light.shape[0]-1)//period-1,(n,),device="cuda")+phase[i]
    t = k+age
    j = lookup[t%period,i]
    base = light[k,i,ch]
    scale = 100/(base+.1)
    own = (base-light[k-period,i,ch])*scale/period
    values = (light[t[:,None],j,ch[:,None]]-light[(t-period)[:,None],j,ch[:,None]])*scale[:,None]/period
    near = values.mean(-1)
    spread = (values-near[:,None]).abs().mean(-1)
    turn = ((lamp[t]-lamp[k])/age)*((lamp[k]-lamp[k-period])/period)*16
    x = features(own,near,spread,base,material[i,ch],distance[t,i],age,turn,period)
    target = (light[t,i,ch]-base)*scale
    return x,torch.stack([own*age,near*age],-1),target


def train(ten=False):
    out = TEN if ten else OUT
    out.mkdir(exist_ok=True)
    periods = (10,) if ten else (2,4)
    torch.manual_seed(361)
    raw = torch.load(OUT/"cornell.pt",weights_only=True,map_location="cuda")
    data = [raw[k] for k in ("incoming","rho","distance")]
    data.append(torch.tensor([lamp_position(i/2) for i in range(len(data[0]))],device="cuda"))
    net = make_net().cuda()
    optim = torch.optim.AdamW(net.parameters(),lr=.008)
    stencils = {period:stencil(data[0].shape[1],period) for period in periods}
    log = []
    for it in range(1600):
        period = periods[it%len(periods)]
        x,velocity,y = batch(data,period,*stencils[period],16384)
        optim.zero_grad(set_to_none=True)
        prediction = (net(x)*velocity).sum(-1)
        loss = torch.nn.functional.smooth_l1_loss(prediction,y,beta=.3)
        loss.backward()
        optim.step()
        if it==1199:
            optim.param_groups[0]["lr"] = .001
        if it%400 in (398,399):
            info = dict(step=it+1,period=period,learned=loss.item(),
                        temporal=torch.nn.functional.smooth_l1_loss(velocity[:,0],y,beta=.3).item(),
                        hold=torch.nn.functional.smooth_l1_loss(torch.zeros_like(y),y,beta=.3).item())
            log.append(info)
            print(info,flush=True)
    torch.save(net.cpu().state_dict(),out/"predict.pt")
    (out/"training.json").write_text(json.dumps(dict(teacher_pct=raw["check_pct"],log=log),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ten",action="store_true")
    train(parser.parse_args().ten)

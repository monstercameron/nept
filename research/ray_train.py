"""Fit camera reconstruction on moving Cornell spheres, without bay images."""
import argparse
import json
import torch

from adaptive import camera,compile_view
from cornell import Cornell
from moving_objects import pose,lamp_position
from predict_data import OUT as DATA
from ray_predict import RayCamera,network,OUT


def tone(x):
    x = x.clamp_min(1e-6)*.88
    return ((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14)).clamp(1e-8,1).pow(1/2.2)


@torch.no_grad()
def examples():
    s = Cornell(8,1024)
    s.setup()
    size = (960,540)
    teacher = torch.load(DATA/"cornell.pt",map_location="cuda",weights_only=True)["incoming"]
    view = camera(s,compile_view(),32)
    samples = torch.quasirandom.SobolEngine(4,scramble=True,seed=34102).draw(1024).cuda()
    cams = [RayCamera(s,k,False,record=True,size=size) for k in ("dense","half","quarter","guard")]
    rows = []
    for i in range(1,289):
        s.balls.copy_(torch.tensor(pose(i/2,"all"),device="cuda"))
        s.scene[2,2] = 2/9+lamp_position(i/2)/144
        cache = teacher[i]
        for cam in cams:
            cam(size,256,cache)
        if i%9!=0:
            continue
        s.sequence,original = samples,s.sequence
        target = view(size,1024,cache)
        s.sequence = original
        ix = torch.where(cams[0].tags.flatten()>0)[0]
        for cam in cams:
            ids = ix[torch.randint(len(ix),(12288,),device="cuda")]
            rows.append(torch.cat((cam.records.view(-1,24)[ids],tone(target.view(-1,3)[ids])),1))
        if i%72==0:
            print("Cornell frame",i,flush=True)
    return torch.cat(rows)


@torch.no_grad()
def local_examples():
    # Same scene, different supervised poses and independent camera targets.
    from adaptive import FULL_HD
    from orbital import kernel
    from predict_bench import FRAMES,LENGTH,job
    poses = [i for i in range(1,LENGTH+1) if i%48 in (8,17,26,39,43)]
    assert set(poses).isdisjoint(FRAMES)
    jobs = [job("neural10",False,camera_factory=lambda s:RayCamera(s,k,False,record=True))
            for k in ("dense","half","quarter","guard")]
    _,x,s,_,_,_,_ = jobs[0]
    view = camera(s,kernel("adaptive_view"),32)
    samples = torch.quasirandom.SobolEngine(4,scramble=True,seed=34103).draw(1024).cuda()
    rows = []
    for i in range(1,LENGTH+1):
        for render,*_ in jobs:
            render(i)
        if i not in poses:
            continue
        s.sequence,original = samples,s.sequence
        target = view(FULL_HD,1024,x/s.rho)
        s.sequence = original
        ix = torch.where(jobs[0][5].tags.flatten()>0)[0]
        for _,state,_,_,_,cam,_ in jobs:
            assert torch.equal(state,x)
            ids = ix[torch.randint(len(ix),(16384,),device="cuda")]
            rows.append(torch.cat((cam.records.view(-1,24)[ids],tone(target.view(-1,3)[ids])),1))
        if i%48==43:
            print("Orbital frame",i,flush=True)
    return torch.cat(rows),poses


def train(local=False):
    folder = OUT/"local" if local else OUT
    folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(1741)
    data,poses = local_examples() if local else (examples(),list(range(9,289,9)))
    assert torch.isfinite(data).all()
    net = network().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.008)
    log = []
    for it in range(1600):
        rows = data[torch.randint(len(data),(8192,),device="cuda")]
        w = net(rows[:,:12])
        rgb = (w[:,:,None]*rows[:,12:24].reshape(-1,4,3)).sum(1)
        diff = tone(rgb)-rows[:,24:]
        loss = diff.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it==1199:
            opt.param_groups[0]["lr"] = .001
        if it%400==399:
            rmse = 255*loss.item()**.5
            print(it+1,rmse,flush=True)
            log.append([it+1,rmse])
    torch.save(net.cpu().state_dict(),folder/"weights.pt")
    (folder/"training.json").write_text(json.dumps(dict(records=len(data),poses=poses,batch_rmse=log),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local",action="store_true")
    train(parser.parse_args().local)

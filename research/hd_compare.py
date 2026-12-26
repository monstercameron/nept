"""Paired 1080p quality and timing, original Fast versus queued implementations."""
import json

import numpy as np
import torch
from PIL import Image

from adaptive import camera, compile_view, FULL_HD
from cornell import Cornell, clock, display_rgb, network
from hd_bench import OUT, stats
from hd_camera import HDCamera
from motion_model import load, prepare
from moving_objects import N, capture, lamp_position, make_lamp, solve
from selective import PathIndex, compile_index
from shape_runtime import SELECTED, ShapeCamera


@torch.no_grad()
def run():
    OUT.mkdir(exist_ok=True)
    model, motion = network(), load()
    kernels = compile_index()
    jobs = {}
    for label, profile in (("original",-1),("full",0),("lite",1)):
        s = Cornell(8,1024)
        s.setup()
        idx = PathIndex(s,kernels,[0,1,2,3])
        lamp = make_lamp(s)
        initial = list(solve(s.transport,s.rho,s.e,model,6))[-1]
        draw = (ShapeCamera(s,SELECTED,size=FULL_HD) if profile<0 else HDCamera(s,profile))
        render,x = capture(s,model,lamp,256,"all",initial,idx.update,substeps=2,
                           coefficients=prepare(motion,s.rho),camera=draw,size=FULL_HD)
        draw.reset()
        jobs[label] = (render,s,x,draw,lamp)
    _,s,_,_,lamp = jobs["original"]
    ref_view = camera(s,compile_view(),256)
    independent = torch.quasirandom.SobolEngine(4,scramble=True,seed=8855).draw(2048).cuda()
    quality = {k:[] for k in jobs}
    for i in range(1,2*N+1):
        images = {k:j[0](i) for k,j in jobs.items()}
        if i not in (1,50,96,144,191,238,275,288):
            continue
        e = lamp(lamp_position(i/2))
        ref = list(solve(s.transport,s.rho,e,model,24))[-1]
        assert (s.rho*s.transport(e+ref)-ref).abs().max()<2e-6
        seq = s.sequence
        s.sequence = independent
        target = display_rgb(ref_view(FULL_HD,2048,ref/s.rho)).cpu().numpy()
        s.sequence = seq
        if i==50:
            Image.fromarray(target).save(OUT/"reference.png")
        for key,(_,_,x,draw,_) in jobs.items():
            assert torch.equal(x,jobs["original"][2])
            assert torch.equal(draw.tags,jobs["original"][3].tags)
            if key=="full":
                assert torch.equal(draw.budget,jobs["original"][3].budget)
                assert np.abs(images[key].astype(np.int16)-images["original"]).max()<=1
            if i==50:
                Image.fromarray(images[key]).save(OUT/f"{key}.png")
            error = (images[key].astype(np.float32)-target)**2
            tags = draw.tags.cpu().numpy()
            quality[key].append(dict(frame=i,rmse=float(np.sqrt(error.mean())),
                rough_rmse=float(np.sqrt(error[(tags>0)&(tags!=3)].mean())),
                rays_per_pixel=draw.budget.float().mean().item()))
        print(i,[round(rows[-1]["rmse"],4) for rows in quality.values()],flush=True)
    times = {k:[] for k in jobs}
    keys = list(jobs)
    for loop in range(2):
        for i in range(1,2*N+1):
            j = i%len(keys)
            order = keys[j:]+keys[:j]
            for key in order if loop==0 else reversed(order):
                start = clock()
                jobs[key][0](i)
                times[key].append(clock()-start)
        print(loop,{k:round(stats(v)["fps"],1) for k,v in times.items()},flush=True)
    summary = {k:dict(**stats(ms),**{m:float(np.mean([r[m] for r in quality[k]]))
                 for m in ("rmse","rough_rmse","rays_per_pixel")}) for k,ms in times.items()}
    print(summary,flush=True)
    (OUT/"paired.json").write_text(json.dumps(dict(resolution=FULL_HD,summary=summary,
        quality=quality,ms=times),indent=2,allow_nan=False))


if __name__=="__main__":
    run()

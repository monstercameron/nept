"""Matched orbital test. Hold the 90% patch predictor and camera pose fixed across methods."""
import argparse
import hashlib
import json
from statistics import mean

import numpy as np
import torch
from PIL import Image

from adaptive import FULL_HD,camera
from cornell import clock,display_rgb
from hd_bench import stats
from hd_camera import HDCamera
from moving_objects import lamp_position
from orbital import Bay,kernel,panel_kernel
from orbital_bench import reference,rms
from predict_bench import LENGTH,FRAMES,hashes,job
from ray_predict import OUT,RayCamera

MODES = ("current","panels","lite","dense","half","half_fixed","quarter","quarter_fixed","guard","guard_fixed")
LOCAL_MODES = ("current","panels","lite","half_local","half_safe","half_fixed",
               "quarter_local","quarter_fixed","guard_local","guard_safe","guard_fixed")


def build(name,**kwargs):
    def make(s):
        if name=="current":
            return HDCamera(s,factory=kernel)
        if name in ("panels","lite"):
            return HDCamera(s,profile=int(name=="lite"),factory=panel_kernel)
        mode,_,variant = name.partition("_")
        return RayCamera(s,mode,learned=variant!="fixed",local=variant=="local",protect=variant=="safe")
    return job("neural10",False,camera_factory=make,**kwargs)


def digest(local=False):
    result = dict(hashes(True),camera=hashlib.sha256((OUT/"weights.pt").read_bytes()).hexdigest())
    if local:
        result["local"] = hashlib.sha256((OUT/"local/weights.pt").read_bytes()).hexdigest()
    return result


@torch.no_grad()
def run(local=False):
    modes = LOCAL_MODES if local else MODES
    folder = OUT/"local" if local else OUT
    frozen = digest(local)
    jobs = {m:build(m) for m in modes}
    rows = {m:[] for m in modes}
    times = {m:[] for m in modes}
    rays = {m:[] for m in modes}
    refscene = Bay()
    refscene.setup()
    lamp = refscene.lamp()
    refscene.sequence = torch.quasirandom.SobolEngine(4,scramble=True,seed=20065).draw(2048).cuda()
    view = camera(refscene,kernel("adaptive_view"),256)
    prev,last = {},-2
    print("Jobs captured",flush=True)
    for i in range(1,LENGTH+1):
        images = {m:v[0](i) for m,v in jobs.items()}
        for m,(_,_,_,_,_,draw,_) in jobs.items():
            rays[m].append(draw.budget.sum().item())
        if i not in FRAMES:
            continue
        _,state,s,_,_,cam,_ = jobs["current"]
        refscene.balls.copy_(s.balls)
        refscene.scene.copy_(s.scene)
        refscene.rebuild()
        ref = reference(refscene,lamp(lamp_position(i/2)))
        target = display_rgb(view(FULL_HD,2048,ref/refscene.rho)).cpu().numpy()
        save = i in (50,144,238)
        if save:
            Image.fromarray(target).save(folder/f"reference_{i}.png")
        tags = cam.tags.cpu().numpy()
        metal = tags>0
        mirror = tags==3
        rough = metal & ~mirror
        for m,(_,x,scene,idx,_,draw,_) in jobs.items():
            assert torch.equal(s.balls,scene.balls) and torch.equal(x,state)
            assert torch.equal(draw.tags,jobs["panels"][5].tags) or m=="current"
            if "_" in m:
                peer = m.split("_")[0]+("_fixed" if local else "")
                assert torch.equal(draw.budget,jobs[peer][5].budget)
            assert torch.isfinite(draw.history).all()
            b = draw.budget.cpu().numpy()
            error = images[m].astype(np.float32)-target
            row = dict(frame=i,rmse=rms(error),rough=rms(error[rough]),mirror=rms(error[mirror]),
                       edge=rms(error[tags<0]),metal=rms(error[metal]),
                       skipped_pct=100*float((b[metal]==0).mean()),
                       rough_skip=100*float((b[rough]==0).mean()),
                       mirror_skip=100*float((b[mirror]==0).mean()))
            if last==i-1:
                change = error-prev[m]
                row.update(motion=rms(change),metal_motion=rms(change[metal]))
            prev[m] = error
            rows[m].append(row)
            if save:
                Image.fromarray(images[m]).save(folder/f"{m}_{i}.png")
        last = i
        if save:
            print(i,{m:round(rows[m][-1]["rmse"],3) for m in modes},flush=True)
    for loop in range(2):
        for i in range(1,LENGTH+1):
            j = i%len(modes)
            order = modes[j:]+modes[:j]
            for m in order if loop==0 else reversed(order):
                start = clock()
                jobs[m][0](i)
                times[m].append(clock()-start)
        print(loop,{k:round(mean(t),3) for k,t in times.items()},flush=True)
    summary = {}
    for m in modes:
        if "_" in m:
            assert rays[m]==rays[m.split("_")[0]+("_fixed" if local else "")]
        info = dict(**stats(times[m]),rays=mean(rays[m]))
        for k in rows[m][-1]:
            if k!="frame":
                info[k]=mean(r[k] for r in rows[m] if k in r)
        summary[m]=info
        print(m,[(k,round(info[k],3)) for k in ("fps","rays","rmse","rough","mirror","edge","motion")])
    assert frozen==digest(local)
    result = dict(checkpoints=frozen,summary=summary,quality=rows,ms=times,rays=rays)
    (folder/"run.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local",action="store_true")
    run(parser.parse_args().local)

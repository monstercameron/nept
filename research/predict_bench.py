"""Matched frozen orbital-bay transfer with unchanged HD camera and materials."""
import argparse
import hashlib
import re
import json
from statistics import mean

import numpy as np
import torch
from PIL import Image

from adaptive import FULL_HD,camera
from cornell import clock,display_rgb,network
from hd_camera import HDCamera
from hd_bench import stats
from motion_model import load,prepare
from moving_objects import capture,solve,lamp_position,N
from orbital import Bay,flight,kernel
from orbital_bench import CHECKS,reference,relative,rms,fingerprints
from predict_solver import Predictor
from predict_data import OUT
from predict_train import TEN

LENGTH = 2*N
MODES = ("HD","fixed2","neural2","fixed4","neural4")
TEN_MODES = ("HD","neural4","fixed10","frozen10","neural10")
FRAMES = sorted(set(CHECKS) | {k+j for k in (48,96,144,192,240) for j in (0,1,2,3)})


def job(name,lighting_only,*,substeps=2,bgr=False,camera_factory=None):
    s = Bay()
    s.setup()
    idx = s.index()
    lamp = s.lamp()
    model = network()
    initial = list(solve(s.transport,s.rho,s.e,model,6))[-1]
    solver = None
    if name!="HD":
        kind,period = re.fullmatch(r"(neural|fixed|frozen)(2|4|10)",name).groups()
        solver = Predictor(s,idx,initial,int(period),kind)
    coeff = prepare(load(),s.rho) if solver is None else None
    # The isolated lighting timer includes graph submission and a one-pixel readback.
    if lighting_only:
        draw = lambda size,spp,x:x[:,:1]
    else:
        draw = camera_factory(s) if camera_factory else HDCamera(s,factory=kernel)
    render,state = capture(s,model,lamp,256,"all",initial,idx.update,substeps=substeps,bgr=bgr,
                           coefficients=coeff,camera=draw,size=FULL_HD,
                           pose_fn=flight,patch_solver=solver)
    if not lighting_only:
        draw.reset()
    return render,state,s,idx,lamp,draw,solver


@torch.no_grad()
def bench(lighting_only,ten=False):
    modes = TEN_MODES if ten else MODES
    out = TEN if ten else OUT
    jobs = {name:job(name,lighting_only) for name in modes}
    rows = {k:[] for k in jobs}
    times = {k:[] for k in jobs}
    counts = {k:[] for k in jobs}
    if not lighting_only:
        s = jobs["HD"][2]
        view = camera(s,kernel("adaptive_view"),256)
        sobol = torch.quasirandom.SobolEngine(4,scramble=True,seed=20065).draw(2048).cuda()
    last,prev = -2,{}
    for i in range(1,LENGTH+1):
        images = {k:v[0](i) for k,v in jobs.items()}
        for k,v in jobs.items():
            counts[k].append(v[3].size.item())
        if lighting_only or i not in FRAMES:
            continue
        _,_,s,_,lamp,cam,_ = jobs["HD"]
        ref = reference(s,lamp(lamp_position(i/2)))
        seq,s.sequence = s.sequence,sobol
        target = display_rgb(view(FULL_HD,2048,ref/s.rho)).cpu().numpy()
        s.sequence = seq
        save = i in (50,144,238)
        if save:
            Image.fromarray(target).save(out/f"reference_{i}.png")
        for name,(_,x,scene,idx,_,draw,solver) in jobs.items():
            assert torch.equal(s.balls,scene.balls)
            assert torch.equal(cam.budget,draw.budget)
            assert torch.isfinite(x).all() and x.min()>=0
            if solver is not None:
                assert solver.phase.item()==i%solver.period
                if save:
                    active = solver.schedule[(i-1)%solver.period].long()
                    active = active[active>=0]
                    assert torch.equal(scene.hits[active],s.hits[active])
                    assert torch.equal(scene.weights[active],s.weights[active])
            error = images[name].astype(np.float32)-target
            row = dict(frame=i,rmse=rms(error),patch=relative(x,ref),
                       hd_delta=rms(images[name].astype(np.float32)-images["HD"]))
            if ten and solver is not None:
                age = (i-1-solver.labels)%solver.period
                row["by_age"] = [relative(x[:,age==a],ref[:,age==a]) for a in range(solver.period)]
            if last==i-1:
                row["motion"] = rms(error-prev[name])
            rows[name].append(row)
            prev[name] = error
            if save:
                Image.fromarray(images[name]).save(out/f"{name}_{i}.png")
                if name==("neural10" if ten else "neural4"):
                    delta = np.abs(images[name].astype(np.int16)-images["neural4" if ten else "HD"])
                    Image.fromarray(np.minimum(delta*32,255).astype(np.uint8)).save(out/f"delta_{i}.png")
        last = i
        if save:
            print(i,[round(rows[k][-1]["patch"],3) for k in jobs],flush=True)
    for cycle in range(2):
        for i in range(1,LENGTH+1):
            j = i%len(modes)
            order = modes[j:]+modes[:j]
            for name in order if cycle==0 else reversed(order):
                start = clock()
                jobs[name][0](i)
                times[name].append(clock()-start)
        print("lighting" if lighting_only else "1080p",cycle,
              {k:round(mean(t),3) for k,t in times.items()},flush=True)
    summary = {}
    for k,t in times.items():
        assert torch.isfinite(jobs[k][1]).all()
        summary[k] = dict(**stats(t),rays=mean(counts[k]))
        if not lighting_only:
            for metric in ("rmse","motion","patch","hd_delta"):
                summary[k][metric] = mean(r[metric] for r in rows[k] if metric in r)
            summary[k]["max_patch"] = max(r["patch"] for r in rows[k])
    print(summary,flush=True)
    return dict(summary=summary,quality=rows,ms=times,retraced=counts)


def hashes(ten=False):
    result = dict(fingerprints(),predict=hashlib.sha256((OUT/"predict.pt").read_bytes()).hexdigest())
    if ten:
        result["predict10"] = hashlib.sha256((TEN/"predict.pt").read_bytes()).hexdigest()
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ten",action="store_true")
    ten = parser.parse_args().ten
    out = TEN if ten else OUT
    frozen = hashes(ten)
    for key in ("renderer","lighting"):
        result = bench(key=="lighting",ten)
        assert frozen==hashes(ten)
        result["checkpoints"] = frozen
        (out/f"{key}.json").write_text(json.dumps(result,indent=2,allow_nan=False))

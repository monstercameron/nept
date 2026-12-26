"""Frozen transfer test. Full HD, paired trajectories, independent camera samples."""
import hashlib
import json

import numpy as np
import torch
from PIL import Image

from adaptive import FULL_HD, camera, compile_view
from controls import WEIGHTS, network
from cornell import ROOT, Cornell, clock, display_rgb
from hd_bench import stats
from hd_camera import HDCamera
from motion_model import load, prepare
from moving_objects import N, capture, lamp_position, make_lamp, pose, solve
from orbital import Bay, OUT, flight, kernel
from selective import PathIndex, compile_index
from shape_runtime import SELECTED

CHECKS = (1, 49, 50, 95, 96, 143, 144, 190, 191, 237, 238, 274, 275, 287, 288)


def reference(s, e):
    # A plain fixed point independent of the trained optimizer.
    x = torch.zeros_like(e)
    for i in range(80):
        y = s.rho*s.transport(e+x)
        if i%8==7 and (y-x).abs().max().item()<2e-6:
            return y
        x = y
    raise RuntimeError("Reference did not converge")


def relative(x, target):
    return (100*(x-target).norm()/target.norm()).item()


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def fingerprints():
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [WEIGHTS,ROOT/"model_results/motion_8.pt",ROOT/"shape_results/weights.pt"]}


@torch.no_grad()
def run():
    OUT.mkdir(exist_ok=True)
    frozen = fingerprints()
    model, motion = network(), load()
    jobs, initial_error = {}, {}
    for label in ("cornell","bay","flat","plain","lite"):
        original = label=="cornell"
        s = Cornell(8,1024) if original else Bay()
        s.setup()
        idx = PathIndex(s,compile_index(),[0,1,2,3]) if original else s.index()
        lamp = make_lamp(s) if original else s.lamp()
        torch.testing.assert_close(lamp(0.),s.e)
        method = "uniform" if label=="plain" else model
        initial = list(solve(s.transport,s.rho,s.e,method,6))[-1]
        initial_error[label] = relative(initial,reference(s,s.e))
        coeff = (1.,0.,.8) if label=="plain" else prepare(motion,s.rho)
        policy = "fixed" if label in ("plain","flat") else SELECTED
        draw = HDCamera(s,int(label=="lite"),policy=policy,factory=None if original else kernel)
        render,x = capture(s,method,lamp,256,"all",initial,idx.update,substeps=2,
                           coefficients=coeff,camera=draw,size=FULL_HD,
                           pose_fn=pose if original else flight)
        draw.reset()
        jobs[label] = (render,s,x,draw,lamp,idx)
        print(label,"initial error",initial_error[label],flush=True)

    quality = {k:[] for k in jobs}
    times = {k:[] for k in jobs}
    prev, last = {}, -2
    independent = torch.quasirandom.SobolEngine(4,scramble=True,seed=20065).draw(2048).cuda()
    views = {key:camera(jobs[key][1],compile_view() if key=="cornell" else kernel("adaptive_view"),256)
             for key in ("cornell","bay")}
    # A second independently sampled transport cache tests the size of the
    # discretization/sampling error omitted by the matched-link comparison.
    probe = Bay(8,4096)
    probe.samples = torch.quasirandom.SobolEngine(4,scramble=True,seed=10213).draw(4096).cuda()
    probe.setup()
    probe_lamp = probe.lamp()
    probe.sequence = independent
    probe_view = camera(probe,kernel("adaptive_view"),256)
    external = []
    max_missed = 0
    for i in range(1,2*N+1):
        images = {k:job[0](i) for k,job in jobs.items()}
        if i not in CHECKS:
            continue
        for group,labels in (("bay",["bay","flat","plain","lite"]),("cornell",["cornell"])):
            _,s,x,draw,lamp,idx = jobs[group]
            if group=="bay":
                assert idx.cells[0].item()>0
                # Compare all destinations and weights against independent full traversal.
                hits, weights = s.hits.clone(),s.weights.clone()
                s.rebuild()
                assert torch.equal(hits,s.hits) and torch.equal(weights,s.weights)
                max_missed = max(max_missed,int(s.missed.item()))
                assert s.missed.item()<s.hits.numel()*1e-5
                assert torch.equal(jobs["flat"][2],x) and torch.equal(jobs["lite"][2],x)
            e = lamp(lamp_position(i/2))
            ref = reference(s,e)
            seq = s.sequence
            s.sequence = independent
            target = display_rgb(views[group](FULL_HD,2048,ref/s.rho)).cpu().numpy()
            s.sequence = seq
            if group=="bay" and i in (50,144,238):
                probe.balls.copy_(s.balls)
                probe.scene.copy_(s.scene)
                probe.rebuild()
                independent_x = reference(probe,probe_lamp(lamp_position(i/2)))
                alt = display_rgb(probe_view(FULL_HD,2048,independent_x/probe.rho)).cpu().numpy()
                external.append(dict(frame=i, cache_rmse=rms(target.astype(np.float32)-alt),
                    bay_rmse=rms(images["bay"].astype(np.float32)-alt),
                    plain_rmse=rms(images["plain"].astype(np.float32)-alt)))
                Image.fromarray(alt).save(OUT/f"independent_{i}.png")
            if i in (50,144,238):
                Image.fromarray(target).save(OUT/f"{group}_reference_{i}.png")
            for key in labels:
                _,scene,y,cam,_,_ = jobs[key]
                assert torch.isfinite(y).all()
                assert torch.equal(draw.tags,cam.tags)
                error = images[key].astype(np.float32)-target
                rough = ((cam.tags>0)&(cam.tags!=3)).cpu().numpy()
                rays = cam.budget.cpu().numpy()
                row = dict(frame=i,rmse=rms(error),rough_rmse=rms(error[rough]),
                    patch_pct=relative(y,ref),rays=float(rays.mean()),rough_spp=float(rays[rough].mean()))
                if i==last+1:
                    row["change_rmse"] = rms((error-prev[key])[rough])
                prev[key] = error
                quality[key].append(row)
                if i in (50,144,238):
                    Image.fromarray(images[key]).save(OUT/f"{key}_{i}.png")
        last=i
        print(i,[(k,round(r[-1]["rmse"],3),round(r[-1]["patch_pct"],3)) for k,r in quality.items()],flush=True)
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
    summary = {}
    for k,rows in quality.items():
        summary[k] = dict(**stats(times[k]),initial_pct=initial_error[k],
                          peak_patch_pct=max(r["patch_pct"] for r in rows))
        for metric in ("rmse","rough_rmse","patch_pct","change_rmse","rays","rough_spp"):
            summary[k][metric] = float(np.mean([r[metric] for r in rows if metric in r]))
    assert fingerprints()==frozen
    print(summary,flush=True)
    data = dict(summary=summary,resolution=FULL_HD,checkpoints=frozen,quality=quality,
                timings=times,independent=external,max_missing_links=max_missed)
    (OUT/"run.json").write_text(json.dumps(data,indent=2,allow_nan=False))


if __name__=="__main__":
    run()

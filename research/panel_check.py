"""Post-test diagnostic. Use identical camera paths, vary filter boundaries only."""
import json
from statistics import mean

import numpy as np
import torch
from PIL import Image

from adaptive import FULL_HD
from cornell import clock, display_rgb, network
from hd_bench import stats
from hd_camera import HDCamera
from motion_model import load, prepare
from moving_objects import capture, solve, N
from orbital import Bay, OUT, flight, kernel, panel_kernel
from orbital_bench import fingerprints, rms


@torch.no_grad()
def run():
    prior = json.loads((OUT/"run.json").read_text())
    assert prior["checkpoints"] == fingerprints()
    model = network()
    jobs = {}
    for name, factory in [("original",kernel),("panels",panel_kernel)]:
        s=Bay()
        s.setup()
        index=s.index()
        initial=list(solve(s.transport,s.rho,s.e,model,6))[-1]
        draw=HDCamera(s,factory=factory)
        render,_=capture(s,model,s.lamp(),256,"all",initial,index.update,substeps=2,
                         coefficients=prepare(load(),s.rho),camera=draw,size=FULL_HD,pose_fn=flight)
        draw.reset()
        jobs[name]=render,draw
    scores = {k:[] for k in ("raw","original","panels")}
    times = {k:[] for k in jobs}
    for i in range(1,2*N+1):
        imgs={k:r(i) for k,(r,d) in jobs.items()}
        if i not in (50,144,238):
            continue
        a,b=(j[1] for j in jobs.values())
        assert torch.equal(a.budget,b.budget) and torch.equal(a.raw,b.raw)
        mask=((a.tags>0)&(a.tags!=3)).cpu().numpy()
        imgs["raw"]=display_rgb(a.raw).cpu().numpy()
        target=np.array(Image.open(OUT/f"bay_reference_{i}.png")).astype(np.float32)
        previous=np.array(Image.open(OUT/f"bay_{i}.png")).astype(np.float32)
        assert rms(previous-imgs["original"])<.01
        for key,img in imgs.items():
            scores[key].append(dict(frame=i,rmse=rms(img-target),rough=rms((img-target)[mask])))
        Image.fromarray(imgs["panels"]).save(OUT/f"panels_{i}.png")
        print(i,[r[-1] for r in scores.values()],flush=True)
    for i in range(1,2*N+1):
        for key in (list(jobs) if i%2 else reversed(jobs)):
            start=clock()
            jobs[key][0](i)
            times[key].append(clock()-start)
    result={k:{metric:mean(row[metric] for row in rows) for metric in ("rmse","rough")}
            for k,rows in scores.items()}
    for k,ms in times.items():
        result[k].update(stats(ms))
    print(result,flush=True)
    (OUT/"panels.json").write_text(json.dumps(dict(summary=result,scores=scores,ms=times),
                                             indent=2,allow_nan=False))


if __name__=="__main__":
    run()

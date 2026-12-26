"""Time experiment 017's most aggressive mode and its actual high-sample reference."""
import json
import sys
import torch
import numpy as np
from PIL import Image

from adaptive import FULL_HD,camera
from cornell import clock,display_rgb
from hd_bench import stats
from moving_objects import lamp_position
from orbital import Bay,flight,kernel
from orbital_bench import reference,rms
from predict_bench import LENGTH,FRAMES
from ray_bench import build,digest,OUT


@torch.no_grad()
def run():
    folder = OUT/"local"
    previous = json.loads((folder/"run.json").read_text())
    assert digest(True)==previous["checkpoints"]
    jobs = {name:build(name) for name in ("quarter_local","quarter_fixed","current")}
    s = Bay()
    s.setup()
    lamp = s.lamp()
    s.sequence = torch.quasirandom.SobolEngine(4,scramble=True,seed=20065).draw(2048).cuda()
    view = camera(s,kernel("adaptive_view"),256)
    poses = torch.tensor([flight(i/2) for i in range(LENGTH+1)],device="cuda")
    def high(i):
        s.balls.copy_(poses[i])
        pos = lamp_position(i/2)
        s.scene[2,2] = 2/9+pos/144
        s.rebuild()
        x = reference(s,lamp(pos))
        return display_rgb(view(FULL_HD,2048,x/s.rho)).cpu().numpy()

    renders = {k:v[0] for k,v in jobs.items()}
    renders["reference"] = high
    times = {k:[] for k in renders}
    poses_checked = []
    for i in (1,2,3):
        high(i)
    for i in range(1,LENGTH+1):
        for j in jobs.values():
            j[0](i)
    names = list(renders)
    for i in range(1,LENGTH+1):
        if i not in FRAMES:
            for j in jobs.values():
                j[0](i)
            continue
        shift = len(poses_checked)%len(names)
        images = {}
        for name in names[shift:]+names[:shift]:
            start = clock()
            images[name] = renders[name](i)
            times[name].append(clock()-start)
        assert all(torch.equal(s.balls,j[2].balls) for j in jobs.values())
        if i in (50,144,238):
            assert np.array_equal(images["reference"],np.array(Image.open(folder/f"reference_{i}.png")))
        poses_checked.append(dict(frame=i,rmse=rms(images["quarter_local"].astype(np.float32)-images["reference"])))
    summary = {k:stats(t) for k,t in times.items()}
    print(summary,flush=True)
    data = dict(summary=summary,poses=poses_checked,ms=times,checkpoints=digest(True))
    (folder/"reference_fps.json").write_text(json.dumps(data,indent=2,allow_nan=False))


@torch.no_grad()
def continuous():
    path = OUT/"local/reference_fps.json"
    data = json.loads(path.read_text())
    assert data["checkpoints"]==digest(True)
    renderer = build("quarter_local")
    times = []
    for lap in range(3):
        for i in range(1,LENGTH+1):
            start = clock()
            renderer[0](i)
            if lap:
                times.append(clock()-start)
    data["continuous"] = dict(summary=stats(times),ms=times)
    print(data["continuous"]["summary"])
    path.write_text(json.dumps(data,indent=2,allow_nan=False))


if __name__=="__main__":
    continuous() if "--continuous" in sys.argv else run()

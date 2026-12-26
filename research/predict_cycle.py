"""Check the rotating schedule over the full joint period of animation and refresh."""
import json
import math

import torch

from moving_objects import lamp_position
from orbital_bench import reference
from predict_bench import job,LENGTH,TEN_MODES,hashes
from predict_train import TEN


@torch.no_grad()
def run():
    output = json.loads((TEN/"renderer.json").read_text())
    assert output["checkpoints"] == hashes(True)
    loops = math.lcm(LENGTH,10,4)//LENGTH
    refs = []
    jobs = {name:job(name,True) for name in TEN_MODES}
    hd,_,scene,_,lamp,_,_ = jobs["HD"]
    for i in range(1,LENGTH+1):
        hd(i)
        refs.append(reference(scene,lamp(lamp_position(i/2))))
        if i%72==0:
            print("references",i,flush=True)
    data = {}
    for name,(render,state,s,_,_,_,solver) in jobs.items():
        # Start after one trajectory for every method, preserving solver history.
        if name!="HD":
            for i in range(1,LENGTH+1):
                render(i)
        errors = []
        for j in range(loops):
            for i,ref in enumerate(refs,1):
                render(i)
                errors.append(100*(state-ref).norm()/ref.norm())
            if solver is not None:
                assert solver.phase.item()==((j+2)*LENGTH)%solver.period
        x = torch.stack(errors)
        assert torch.isfinite(x).all()
        y = x.reshape(loops,LENGTH)
        result = dict(mean_pct=x.mean().item(),max_pct=x.max().item(),
                      p95_pct=x.quantile(.95).item(),cycle_means=y.mean(1).tolist(),
                      worst_pose=int(x.argmax().item()%LENGTH)+1)
        print(name,result,flush=True)
        data[name] = dict(summary=result,patch_pct=y.tolist())
    assert output["checkpoints"] == hashes(True)
    (TEN/"cycle.json").write_text(json.dumps(data,indent=2,allow_nan=False))


if __name__=="__main__":
    run()

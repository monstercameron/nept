"""Compare separately rendered frames with matching per-receiver targets."""
from pathlib import Path
import json, sys
import numpy as np

base=Path(__file__).resolve().parents[1]/".research/shadow-data"
mode=sys.argv[1]
ref=base/(mode+"-analytic")
files=sorted(ref.glob("*.bin"))
if len(files)!={"valid":21,"test":35}[mode]:
    raise ValueError("Missing analytic data")

def load(file):
    return np.fromfile(file,"<f4").reshape(-1,12)

def display(file):
    return np.fromfile(file.with_suffix(".rgba"),np.uint8).reshape(432,768,4)[:,:,:3].astype(np.float32)

scores={}
for path in sorted(base.glob(mode+"-*")):
    if path.name.endswith("-reference"):
        continue
    errors=[]
    image_mse=[]
    removal=[]
    for file in files:
        x=load(path/file.name)
        y=load(file)
        assert np.array_equal(x[:,8],y[:,8]) and np.array_equal(x[:,10:],y[:,10:])
        assert np.isfinite(x).all()
        errors.append(x[:,9]-x[:,8])
        if mode=="test":
            diff=display(path/file.name)-display(base/"test-reference"/file.name)
            image_mse.append(float(np.mean(diff**2)))
            # Bare plank underneath the green bottle's former shadow, at 60% resolution.
            if file.stem in ("0-17","0-18","0-21","0-26"):
                removal.append(float(np.mean(abs(diff[250:256,222:245]))))
    def rmse(xs):
        return float(np.sqrt(np.mean(np.concatenate(xs).astype(np.float64)**2)))
    metrics=dict(rmse=rmse(errors),mae=float(np.mean(np.abs(np.concatenate(errors)))),
                 paths=[rmse(errors[i:i+7]) for i in range(0,len(files),7)])
    if image_mse:
        metrics.update(display_rmse=float(np.sqrt(np.mean(image_mse))),
                       display_paths=np.sqrt(np.mean(np.reshape(image_mse,(-1,7)),axis=1)).tolist(),
                       removal_mae=removal)
    scores[path.name]=metrics
    print(path.name,metrics)
(base/(mode+".json")).write_text(json.dumps(scores,indent=2))

"""Regenerate full-precision fixtures for checkpoints made with TF32 enabled."""
import json
import sys
from pathlib import Path
import numpy as np

def fix(path):
    model=json.loads(path.read_text())
    x=np.array(model["inputs"],dtype="f")
    weights=np.array(model["weights"],dtype="f")
    pos=0
    for width in model["hidden"]+[len(model["outputs"][0])]:
        size=x.shape[-1]*width
        mat=weights[pos:pos+size].reshape(width,-1)
        pos+=size
        x=x@mat.T+weights[pos:pos+width]
        pos+=width
        if pos<len(weights):
            x=np.maximum(x,0.)
    assert pos==len(weights)
    y=1./(1.+np.exp(-x))
    error=abs(np.array(model["outputs"])-y).max()
    print(path.name, "fixture change", error)
    model["outputs"]=y.tolist()
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(model,indent=2))
    tmp.replace(path)

if __name__=="__main__":
    for name in sys.argv[1:]:
        for path in Path(name).glob("[0-9]*.json"):
            fix(path)

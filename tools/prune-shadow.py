"""Remove silent hidden units using only the original training paths."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
source=root/"src/range/shadow.json"
model=json.loads(source.read_text())
w=np.array(model["weights"],dtype=np.float32)
assert model["hidden"]==[12,4] and len(w)==170
a,b=w[:96].reshape(12,8),w[96:108]
c,d=w[108:156].reshape(4,12),w[156:160]
e,f=w[160:168].reshape(2,4),w[168:]
peaks=np.zeros(12)
second=np.zeros(4)
files=sorted((root/".research/shadow-data/sequence-analytic").glob("*.bin"))
assert len(files)==336, "Generate the 12 training sequences first"
for path in files:
    x=np.fromfile(path,"<f4").reshape(-1,12)[:,:8]
    x[:,:3]=abs(x[:,:3]*2-1)
    x[:,3]*=min(1,int(path.stem.split("-")[1])/8)
    h=np.maximum(0,x@a.T+b)
    y=np.maximum(0,h@c.T+d)
    peaks=np.maximum(peaks,h.max(axis=0))
    second=np.maximum(second,y.max(axis=0))

i,j=peaks>0,second>0
print("Retained units",np.where(i)[0],np.where(j)[0])
params=[a[i],b[i],c[j][:,i],d[j],e[:,j],f]
model["hidden"]=[int(i.sum()),int(j.sum())]
model["weights"]=np.concatenate([p.flatten() for p in params]).tolist()
x=np.array(model["inputs"],dtype=np.float32)
for layer in range(0,6,2):
    x=x@params[layer].T+params[layer+1]
    if layer<4:
        x=np.maximum(x,0)
model["outputs"]=(1/(1+np.exp(-x))).tolist()
print("Parameters",len(model["weights"]))
(root/".research/shadow-data/models/pruned.json").write_text(json.dumps(model))

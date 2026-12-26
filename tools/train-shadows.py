"""Fit bounded spatial and temporal mixing gates against range visibility."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import torch
from torch import nn

root = Path(__file__).resolve().parents[1]
data_dir = root / ".research/shadow-data"
out = data_dir / "models"
out.mkdir(exist_ok=True)
seed = 1207

def dataset(split):
    files = sorted((data_dir / (split + "-analytic")).glob("*.bin"))
    if len(files) != {"train":84, "valid":21}[split]:
        raise ValueError("Run range-shadows.mjs for " + split)
    data = torch.from_numpy(np.concatenate([np.fromfile(p, "<f4").reshape(-1,12)[:,:9]
                                             for p in files])).cuda()
    assert torch.isfinite(data).all()
    return data

def apply(model, rows):
    gates = model(rows[:,:8])
    spatial = torch.lerp(rows[:,0], rows[:,1], gates[:,0])
    return torch.lerp(spatial, rows[:,2], gates[:,1]*rows[:,3])

def export(model, hidden, steps, name, rows, score):
    x = rows[::max(1,len(rows)//128)][:128].clone()
    # Include nontrivial disagreement in the PyTorch-to-WGSL fixtures.
    x = x[(x[:,7]>.05).argsort(descending=True)[:12],:8]
    data = dict(hidden=hidden,steps=steps,seed=seed,validation_rmse=score,
                weights=torch.cat([p.flatten() for p in model.parameters()]).tolist(),
                inputs=x.tolist(),outputs=model(x).tolist())
    (out / f"{name}-{steps}.json").write_text(json.dumps(data))

def train(name, hidden, train_rows, valid):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(8,hidden[0]),nn.ReLU(),nn.Linear(*hidden),nn.ReLU(),
                          nn.Linear(hidden[1],2),nn.Sigmoid()).cuda()
    lr = torch.tensor(.006,device="cuda")
    opt = torch.optim.AdamW(model.parameters(),lr=lr,capturable=True,fused=True,weight_decay=.001)
    def step():
        opt.zero_grad(set_to_none=True)
        rows = train_rows[torch.randint(len(train_rows),(8192,),device="cuda")]
        loss = (apply(model,rows)-rows[:,8]).square().mean()
        loss.backward()
        opt.step()
    t0 = perf_counter()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    log=[]
    for i in range(11,16001):
        if i==8001:
            lr.fill_(.0015)
        if i==14001:
            lr.fill_(.00035)
        graph.replay()
        if i in (400,1600,4000,8000,12000,16000):
            with torch.no_grad():
                rmse = (apply(model,valid)-valid[:,8]).square().mean().sqrt().item()
                log.append(dict(step=i,rmse=rmse,seconds=round(perf_counter()-t0,2)))
                print(name,log[-1],flush=True)
                if i in (1600,16000):
                    export(model,hidden,i,name,valid,rmse)
    return log

if __name__ == "__main__":
    train_rows, valid = dataset("train"),dataset("valid")
    print(torch.cuda.get_device_name(), len(train_rows),len(valid),flush=True)
    results = {k:train(k,h,train_rows,valid) for k,h in [("compact",[12,4]),("wide",[16,8])]}
    (out/"training.json").write_text(json.dumps(results,indent=2))

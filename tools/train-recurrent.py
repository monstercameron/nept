"""Backpropagate through twelve reprojected shadow estimates per example."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import torch
from torch import nn

root=Path(__file__).resolve().parents[1]
data=root/".research/shadow-data"
out=data/"models"
out.mkdir(exist_ok=True)
seed=1207
length=12
rng=np.random.default_rng(seed)

def windows():
    # Each capture stores receiver pixel + 1 and its reprojected predecessor.
    # Stop a track when a pixel becomes visible or changes surface.
    for path in range(12):
        frames=[]
        for i in range(28):
            frame=np.fromfile(data/"sequence-analytic"/f"{path}-{i}.bin","<f4").reshape(-1,12)
            index=np.full(512*288,-1,dtype=np.int32)
            index[frame[:,10].astype(np.int32)-1]=np.arange(len(frame))
            frames.append((frame,index))
        for end in (11,15,19,23,27):
            ids=rng.integers(len(frames[end][0]),size=16384)
            rows=[]
            for k in range(end,end-length,-1):
                frame=frames[k][0]
                row=frame[ids,:9].copy()
                row[:,7]=min(1,k/8)
                row[ids<0]=0
                rows.append(row)
                if k>0:
                    ids=frames[k-1][1][frame[ids,11].astype(np.int32)]
                    ids[row[:,3]==0]=-1
                    row[ids<0,3]=0
            yield np.stack(rows[::-1])

def sequence_loss(model, batch):
    hist=batch[0,:,2]
    loss=0
    for row in batch.unbind():
        x,near,_,valid,mass,fresh,motion,age,y=row.unbind(dim=1)
        prev=torch.lerp(x,hist,valid)
        # Symmetric features give the same blending policy in light and dark.
        features=torch.stack([(x-.5).abs()*2,(near-.5).abs()*2,(prev-.5).abs()*2,
                              valid*age,mass,fresh,motion,(prev-x).abs()],dim=1)
        gates=model(features)
        hist=torch.lerp(torch.lerp(x,near,gates[:,0]),prev,.94*valid*gates[:,1])
        loss=loss+(hist-y).square().mean()
    return loss/length

def main():
    t=perf_counter()
    torch.manual_seed(seed)
    tracks=torch.from_numpy(np.concatenate(list(windows()),axis=1)).cuda()
    print('Tracks',tracks.shape,perf_counter()-t,flush=True)
    model=nn.Sequential(nn.Linear(8,12),nn.ReLU(),nn.Linear(12,4),nn.ReLU(),
                        nn.Linear(4,2),nn.Sigmoid()).cuda()
    lr=torch.tensor(.006,device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=lr,capturable=True,fused=True,weight_decay=.001)
    def step():
        opt.zero_grad(set_to_none=True)
        batch=tracks[:,torch.randint(tracks.shape[1],(2048,),device="cuda")]
        loss=sequence_loss(model,batch)
        loss.backward()
        opt.step()
        return loss
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss=step()
    fixtures=torch.rand((12,8),device="cuda")
    log=[]
    for i in range(11,16001):
        if i==8001:
            lr.fill_(.0015)
        if i==14001:
            lr.fill_(.00035)
        graph.replay()
        if i in (400,1600,4000,8000,12000,16000):
            log.append(dict(step=i,batch_rmse=loss.item()**.5,seconds=round(perf_counter()-t,2)))
            print(log[-1],flush=True)
            with torch.no_grad():
                result=dict(hidden=[12,4],steps=i,seed=seed,recurrent=True,
                            weights=torch.cat([p.flatten() for p in model.parameters()]).tolist(),
                            inputs=fixtures.tolist(),outputs=model(fixtures).tolist())
                (out/f"sequence-{i}.json").write_text(json.dumps(result))
    (out/"sequence.json").write_text(json.dumps(log,indent=2))

if __name__=="__main__":
    main()

"""Train small reflection estimators with feedback from their own answers."""
import argparse
import copy
import json
import math
from time import perf_counter
import torch
from reflect_model import ROOT,NETS,Tracks,build,restore,predict,cost,evaluate

@torch.no_grad()
def export(model,opt,steps):
    full=copy.deepcopy(model).cpu()
    x=torch.arange(12*16).reshape(-1,12)
    fixture=((x*139)%199).float()/179.
    return dict(steps=steps,seed=opt.seed,hidden=opt.hidden,robust=opt.robust,
                weights=torch.cat([p.flatten() for p in full.parameters()]).tolist(),
                inputs=fixture.tolist(),outputs=full(fixture).tolist())

def train(opt,source,dev):
    folder=NETS/opt.name
    folder.mkdir(parents=True,exist_ok=True)
    def save(name,data):
        tmp=folder/(name+".tmp")
        tmp.write_text(json.dumps(data,indent=2))
        tmp.replace(folder/(name+".json"))
    save("options",vars(opt))
    current,feature=restore(ROOT/"public/models/networks.json")
    baseline=evaluate(current,feature,dev,opt.unroll)
    print("deployed",baseline,flush=True)
    torch.manual_seed(opt.seed)
    net=build(opt.hidden).cuda()
    lr=torch.tensor(opt.lr,device="cuda")
    optim=torch.optim.AdamW(net.parameters(),lr=lr,capturable=True,fused=True,weight_decay=.002)
    def step():
        optim.zero_grad(set_to_none=True)
        rows,links=source.sample(opt.unroll,opt.batch)
        out=predict(net,opt.robust,rows,links)
        loss=cost(out,rows,links,opt.temporal,opt.highlights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        optim.step()
        return loss
    start=perf_counter()
    lane=torch.cuda.Stream()
    lane.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(lane):
        for _ in range(8):step()
    torch.cuda.current_stream().wait_stream(lane)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        loss=step()
    reports=[]
    best=float("inf")
    total=opt.steps
    checks={64,512,2048,*[round(total*i/10) for i in range(1,11)]}
    for i in range(9,total+1):
        if i%64==9:
            lr.fill_(opt.lr*(.08+.92*.5*(1+math.cos(i*math.pi/total))))
        g.replay()
        if i in checks:
            metrics=evaluate(net,opt.robust,dev,opt.unroll)
            row=dict(step=i,seconds=round(perf_counter()-start,2),loss=loss.item(),**metrics)
            if not all(math.isfinite(x) for x in row.values()):
                raise ArithmeticError("Nonfinite loss")
            # Keep exposure and linear error in the ranking to prevent trading
            # darker reflections for a low noise score.
            rank=sum(metrics[k]/baseline[k] for k in ("rmse","mae","temporal","moving","log_rmse"))
            row["rank"]=rank/5.
            reports.append(row)
            print(opt.name,{k:round(v,6) for k,v in row.items()},flush=True)
            ckpt=export(net,opt,i)
            save(str(i),ckpt)
            if rank<best:
                best=rank
                save("best",ckpt)
            save("curve",dict(baseline=baseline,steps=reports))
        elif i%64==0:
            torch.cuda.synchronize()
    return reports

def main():
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--source",default="refl-train")
    p.add_argument("--dev",default="refl-dev")
    p.add_argument("--unroll",type=int,default=12)
    p.add_argument("--batch",type=int,default=8192)
    p.add_argument("--steps",type=int,default=24000)
    p.add_argument("--hidden",nargs=2,type=int,default=[16,8])
    p.add_argument("--lr",type=float,default=.004)
    p.add_argument("--seed",type=int,default=1307)
    p.add_argument("--temporal",type=float,default=.45)
    p.add_argument("--highlights",type=float,default=.7)
    p.add_argument("--original-inputs",dest="robust",action="store_false")
    opt=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    source=Tracks(opt.source)
    dev=Tracks(opt.dev)
    print("Loaded",source.n,dev.n,flush=True)
    train(opt,source,dev)

if __name__=="__main__":
    main()

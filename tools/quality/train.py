"""Train recurrent display filters on motion-compensated NePT clips."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter
import torch
from resolve import DATA,build_net,inputs,tile_sampler,prepare,resolve,objective,checkpoint

def train(config,source,dev):
    root=DATA/"nets"/config["tag"]
    root.mkdir(exist_ok=True,parents=True)
    def save(name,data):
        tmp=root/(name+".tmp")
        tmp.write_text(json.dumps(data,indent=2))
        tmp.replace(root/name)
    save("config.json",config)
    start=perf_counter()
    torch.manual_seed(config["seed"])
    directional=config.get("directional",False)
    model=build_net(config["hidden"],directional).cuda()
    lr=torch.tensor(config["lr"],device="cuda")
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,capturable=True,fused=True,weight_decay=.001)
    length=config["unroll"]
    sample=tile_sampler(source,length,config["batch"],config["side"])
    dev_sample=tile_sampler(dev,length,config["batch"],config["side"])
    sharp=config["sharp"]
    def step():
        optimizer.zero_grad(set_to_none=True)
        rows,target=prepare(sample(),sharp,directional)
        out=resolve(model,rows,sharp,directional)
        loss=objective(out,target,config["temporal"],config["edges"],config["detail"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        optimizer.step()
        return loss
    @torch.no_grad()
    def evaluate():
        with torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(7331)
            errors=[]
            for _ in range(12):
                rows,y=prepare(dev_sample(),sharp,directional)
                rgb=resolve(model,rows,sharp,directional)
                diff=rgb-y
                errors.append(torch.stack([diff.square().mean(),diff.abs().mean(),
                                            diff.diff(dim=0).square().mean()]))
            mse,mae,var=torch.stack(errors).mean(dim=0).tolist()
            return dict(dev_rgb=255*mse**.5,dev_mae=255*mae,dev_temporal_rgb=255*var**.5)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(6):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss=step()
    reports=[]
    total=config["steps"]
    checkpoints=set([32,128,512,total]+[round(total*i/8) for i in range(1,8)])
    print("Training",config,flush=True)
    elapsed=perf_counter()
    for i in range(7,total+1):
        if i%64==7:
            lr.fill_(config["lr"]*(.07+.93*.5*(1.+math.cos(math.pi*i/total))))
        graph.replay()
        if i in checkpoints:
            metrics=evaluate()
            row=dict(step=i,seconds=round(perf_counter()-start,2),loss=loss.item(),**metrics)
            if not all(map(math.isfinite,row.values())):
                raise ArithmeticError("Nonfinite training metrics: "+str(row))
            reports.append(row)
            print(config["tag"],{k:round(v,5) for k,v in row.items()},flush=True)
            save(f"{i}.json",checkpoint(model,config,i))
            save("curve.json",reports)
            elapsed=perf_counter()
        elif i%64==0:
            # Keep the queue short to allow interactive rendering and cancellation.
            torch.cuda.synchronize()
            if perf_counter()-elapsed>=60:
                print(config["tag"],i,"/",total,"loss",loss.item(),flush=True)
                elapsed=perf_counter()
    torch.cuda.synchronize()
    return reports

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--steps",type=int,default=8000)
    cli.add_argument("--batch",type=int,default=10)
    cli.add_argument("--side",type=int,default=36)
    cli.add_argument("--unroll",type=int,default=8)
    cli.add_argument("--hidden",type=int,nargs=2,default=[16,8])
    cli.add_argument("--lr",type=float,default=.004)
    cli.add_argument("--temporal",type=float,default=.42)
    cli.add_argument("--edges",type=float,default=.18)
    cli.add_argument("--detail",type=float,default=0.)
    cli.add_argument("--seed",type=int,default=776)
    cli.add_argument("--bilinear",dest="sharp",action="store_false")
    cli.add_argument("--quick",action="store_true")
    cli.add_argument("--directional",action="store_true")
    cli.add_argument("--dataset",default="edges")
    args=cli.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    def load(split, fallback, quick):
        if args.directional:
            tag=args.dataset+"-"+split
            if not json.loads((DATA/tag/"capture.json").read_text()).get("signed"):
                raise ValueError("Directional training needs signed subpixel differences")
            fallback=(tag,tag+"-ref")
        return inputs(*fallback,quick if args.quick else None)
    source=load("train",("inputs","training-ref"),["door","cart"])
    dev=load("dev",("dev-inputs","reference"),["rack","still"])
    print("Loaded",source.shape,dev.shape,flush=True)
    train(vars(args),source,dev)

if __name__=="__main__":
    main()

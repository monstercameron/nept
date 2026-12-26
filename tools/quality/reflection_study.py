"""Predeclared reflection ablations, sharing a single read-only GPU dataset."""
from argparse import Namespace,ArgumentParser
import json
import math
import torch
from reflect_model import ROOT,NETS,Tracks,restore,evaluate
from reflect_train import train

# Compare capacity, sample diversity, history depth and temporal weighting.
trials={
    "legacy3":dict(robust=False),
    "balanced":{},
    "small":dict(hidden=[8,4]),
    "medium":dict(hidden=[12,6]),
    "wide":dict(hidden=[32,16]),
    "short":dict(unroll=6,batch=16384),
    "long":dict(unroll=24,batch=4096),
    "stable":dict(temporal=1.2),
    "bright":dict(highlights=2.5),
    "spatial":dict(temporal=0.),
    "replicate":dict(seed=5191),
}
def main():
    cli=ArgumentParser()
    cli.add_argument("--only",nargs="+",choices=list(trials))
    cli.add_argument("--steps",type=int,default=24000)
    cli.add_argument("--source",default="refl-train")
    cli.add_argument("--dev",default="refl-dev")
    opt=cli.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train_data=Tracks(opt.source)
    development=Tracks(opt.dev)
    print("Loaded",train_data.n,development.n,"reflection examples",flush=True)
    defaults=dict(unroll=12,batch=8192,steps=opt.steps,lr=.004,temporal=.45,highlights=.7,
                  hidden=[16,8],seed=1307,robust=True,source=opt.source,dev=opt.dev)
    report=ROOT/"results/quality/reflection-study"
    report.mkdir(exist_ok=True,parents=True)
    def score(path):
        model,feature=restore(path)
        # Final comparison uses one common feedback horizon for every trial.
        return evaluate(model,feature,development,24,batch=16384,repeats=48)
    base=score(ROOT/"public/models/networks.json")
    (report/"deployed.json").write_text(json.dumps(base,indent=2))
    for key in opt.only or trials:
        settings=dict(defaults,name=key)
        settings.update(trials[key])
        output=NETS/key
        if (output/"options.json").exists():
            if json.loads((output/"options.json").read_text())!=settings:
                raise ValueError("Checkpoint configuration mismatch for "+key)
        done=(output/"curve.json").is_file() and json.loads((output/"curve.json").read_text())["steps"][-1]["step"]==opt.steps
        if not done:
            print("Training",settings,flush=True)
            train(Namespace(**settings),train_data,development)
        final=score(output/"best.json")
        final["comparative"]=sum(final[k]/base[k] for k in ("rmse","mae","log_rmse","temporal","moving"))/5
        if not all(map(math.isfinite,final.values())):
            raise ValueError("Invalid scores")
        result=dict(options=settings,validation=final,history=json.loads((output/"curve.json").read_text()),
                    best_step=json.loads((output/"best.json").read_text())["steps"])
        (report/(key+".json")).write_text(json.dumps(result,indent=2))
        print("RESULT",key,final,flush=True)
        torch.cuda.empty_cache()

if __name__=="__main__":
    main()

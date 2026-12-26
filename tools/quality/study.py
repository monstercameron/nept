"""Train and replay a controlled display-filter study against development clips."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
from time import perf_counter

root=Path(__file__).resolve().parents[2]
data=root/".research/range-quality"
reports=root/"results/quality/resolve-study"
# Parameters are declared up front. The holdout split is never read here.
trials={
    "sequenceA":[],
    "contrast":["--detail",".6"],
    "contrast2":["--detail","1.5"],
    "movement":["--detail",".9","--temporal","1.15"],
    "edge":["--detail",".9","--edges",".65"],
    "compact":["--detail",".9","--hidden","8","4"],
    "wide":["--detail",".9","--hidden","32","16"],
    "bilinear":["--detail",".9","--bilinear"],
    "long":["--detail",".9","--unroll","24","--batch","6"],
    "replica":["--detail",".9","--seed","9231"],
}

def run(cmd,log,env=None):
    with log.open("a",encoding="utf-8") as f:
        print(" ".join(map(str,cmd)),file=f,flush=True)
        result=subprocess.run(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text(encoding="utf-8",errors="replace")[-2400:],flush=True)
        result.check_returncode()

def replay(name,steps,renderer,log):
    source=data/"nets"/name
    env={**os.environ,"RESOLVE_NET":str(source/f"{steps}.json"),"SKIP_EXISTING":"0"}
    # Reuse a single RGB directory to bound disk use. Archive metrics per run.
    run(["node","tools/quality/capture.mjs","study-dev","dev","768","36","1","0",renderer],log,env)
    run([sys.executable,"tools/quality/score.py","study-dev","reference"],log)
    result=json.loads((data/"study-dev/metrics.json").read_text())
    for file in ("config.json","curve.json"):
        shutil.copy(source/file,reports/f"{name}-{file}")
    (reports/f"{name}.json").write_text(json.dumps(result,indent=2))
    print(name,{k:round(result["mean"][k],4) for k in ("rgb","temporal","detail","edge","mae","outliers")},flush=True)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--renderer",default="src/range/renderer.js")
    cli.add_argument("--only",nargs="+",choices=list(trials))
    args=cli.parse_args()
    start=perf_counter()
    reports.mkdir(parents=True,exist_ok=True)
    steps=16000
    for name in args.only or trials:
        if (reports/f"{name}.json").exists():
            continue
        log=data/(name+"-study.log")
        model=data/"nets"/name/f"{steps}.json"
        print("Starting",name,round(perf_counter()-start,1),"seconds elapsed",flush=True)
        if not model.exists():
            run([sys.executable,"tools/quality/train.py",name,"--steps",str(steps),
                 "--unroll","12","--batch","12","--side","40",*trials[name]],log)
        if name=="sequenceA":
            run([sys.executable,"tools/quality/fixtures.py",model.parent],log)
        replay(name,steps,args.renderer,log)
    print("Finished in",round(perf_counter()-start,1),"seconds",flush=True)

if __name__=="__main__":
    main()

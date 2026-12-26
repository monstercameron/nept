"""Repeat the native shadow benchmark without changing the deployed checkpoint."""
from pathlib import Path
import json
import os
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
data = root / ".research/shadow-data"
models = data / "models"

def run(*args):
    subprocess.run(args, cwd=root, env={**os.environ, "PYTHON":sys.executable}, check=True)

def render(split, *args):
    run("node", "tools/range-shadows.mjs", split, *args)

def score(split):
    run(sys.executable, "tools/score-shadows.py", split)
    return json.loads((data / (split+".json")).read_text())

if __name__ == "__main__":
    for split in ["train", "valid", "sequence"]:
        render(split)
    for script in ["train-shadows", "train-recurrent"]:
        run(sys.executable, f"tools/{script}.py")
    render("valid","fixed")
    for family in ["compact","wide","sequence"]:
        for checkpoint in sorted(models.glob(family+"-*.json")):
            render("valid",checkpoint)
    validation=score("valid")
    names=[label for label in validation if label.startswith("valid-sequence-")]
    winner=min(names,key=lambda label: validation[label]["rmse"])
    model=models/(winner.removeprefix("valid-")+".json")
    print("Best recurrent checkpoint by validation RMSE", model, flush=True)
    render("test")
    render("test","fixed")
    render("test","reference")
    for path in sorted({model,models/"sequence-1600.json",models/"sequence-16000.json"}):
        render("test",path)
    render("test","--invalidate")
    render("test",model,"--invalidate")
    score("test")
    render("bench")
    render("bench",model,"--invalidate")

"""Fit neural-free controls using only the original training set."""
import json
import torch
from torch import nn

from experiment import dataset
from resolution import ROOT
from solver import NePT, iterate, train

OUT = ROOT/"ablation"
WEIGHTS = ROOT/"runs/2026-12-25-001/results/nept.pt"
HORIZON = 12


class Mixer(nn.Module):
    """One learned triple shared across steps, or one per training step."""
    def __init__(self, steps):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(steps,3))

    def coefficients(self):
        a,b,c = self.logits.tanh().unbind(-1)
        return torch.stack([1+.65*a, .65*b, .5+.8*c],dim=-1)

    def forward(self,r,prev,step,rho,coarse,k):
        a,b,c = self.coefficients()[min(k,len(self.logits)-1)]
        return a*r + b*step + c*coarse


class Fixed:
    """No network or runtime feature calculations, only scalar mixing."""
    def __init__(self, values):
        self.values = values

    def __call__(self,r,prev,step,rho,coarse,k):
        a,b,c = self.values[min(k,len(self.values)-1)]
        return a*r + b*step + c*coarse


def network():
    model = NePT().cuda().eval()
    model.load_state_dict(torch.load(WEIGHTS,map_location="cuda",weights_only=True))
    return model


def controls(model):
    values = json.loads((OUT/"coefficients.json").read_text())
    return {"bounce":"bounce", "initial":NePT().cuda().eval(), "uniform":"uniform",
            **{key:Fixed(table) for key,table in values.items()}, "nept":model}


@torch.no_grad()
def distill(data):
    # Freeze one triple per step by averaging the original neural outputs over
    # all training rooms and RGB. No inputs, activations or scene IDs at runtime.
    outputs = []
    model = network()
    def collect(module, args, output):
        a,b,c = output.tanh().unbind(-1)
        outputs.append(torch.stack([1+.65*a,.65*b,.5+.8*c],-1).mean((0,1,2)))
    hook = model.net.register_forward_hook(collect)
    list(iterate(*data,model,HORIZON))
    hook.remove()
    return torch.stack(outputs).tolist()


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(123)
    data,_,_ = dataset(6,32,1024,123,"cuda")
    coefficients = {}
    for name,rows in [("constant",1),("schedule",6)]:
        print("Fitting",name,flush=True)
        model = train(data,250,6,model=Mixer(rows))
        coefficients[name] = model.coefficients().detach().tolist()
    coefficients["frozen"] = distill(data)
    (OUT/"coefficients.json").write_text(json.dumps(coefficients,indent=2))

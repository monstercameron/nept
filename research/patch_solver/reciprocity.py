"""How far the sampled ray list is from the symmetric operator the energy needs."""
import json

import torch

import scenes as sc
from heldout import Case


@torch.no_grad()
def run(layout, factor=2):
    c = Case(layout, 10138, factor, coarse=("parent",))
    f = sc.dense(c.hits).double()
    rho, e = c.rho[0].double(), c.lamp(0)[0].double()
    eye = torch.eye(len(f), device="cuda", dtype=torch.double)
    out = dict(layout=layout, patches=len(f), rho_min=rho.min().item(), rho_max=rho.max().item(),
               asymmetry=((f-f.T).norm()/f.norm()).item(),
               reverse_mass_max=(f.sum(0)-1).abs().max().item())
    s = .5*(f+f.T)
    for ch in range(3):
        m = torch.diag(1/rho[:, ch])
        low = torch.linalg.eigvalsh(m-s)[0].item()
        x = torch.linalg.solve(eye-rho[:, ch, None]*f, rho[:, ch]*(f@e[:, ch]))
        y = torch.linalg.solve(m-s, f@e[:, ch])
        out[f"channel_{ch}"] = dict(smallest_eigenvalue=low, energy_minimum_offset_percent=100*((y-x).norm()/x.norm()).item())
    return out


if __name__ == "__main__":
    sc.res.initialize()
    rows = [run(k) for k in sc.TEST_LAYOUTS]
    print(json.dumps(rows, indent=1))
    (sc.HERE/"results"/"reciprocity.json").write_text(json.dumps(rows, indent=1))

"""Shared per-cell correction of the start value, 513 weights, evaluated in one kernel.

It never changes the equation or its fixed point. The corrected field is used only if its residual is smaller.
"""
import torch
from torch import nn

INPUTS, WIDTH, REACH = 13, 16, 2.5


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(INPUTS, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH), nn.ReLU(),
                                 nn.Linear(WIDTH, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return REACH*torch.tanh(self.net(x))[:, 0]

    def packed(self):
        return torch.cat([p.detach().reshape(-1) for p in self.parameters()]).float().contiguous()


class Starter:
    """Buffers and launches for the learned start. Medium must be set on the solver first."""

    def __init__(self, solver, weights):
        self.s, self.weights = solver, weights
        self.scale = [torch.zeros_like(g.r) for g in solver.grids]
        self.rough = [torch.zeros_like(g.r) for g in solver.grids]
        self.out = torch.zeros_like(solver.grids[0].r)
        self.dump = torch.zeros(solver.grids[0].n, INPUTS, device=self.out.device)

    def launch(self, item, last, write):
        s, g = self.s, self.s.grids[0]
        phi, q = last["phi"], item["q"]
        s.coef(g, phi)
        s.run("gauge", g.n, phi, g.D, q, g.sa, self.rough[0], self.scale[0], *g.shape, g.h, s.wall)
        pairs = []
        for l, c in enumerate(s.grids[1:], 1):
            s.run("down", c.n, self.rough[l-1], self.scale[l-1], self.rough[l], self.scale[l], self.scale[l], *c.shape)
            pairs += [self.rough[l], self.scale[l]]
        s.run("learned", g.n, phi, last["before"], q, last["q"], g.st, last["st"], g.sa, g.D, self.rough[0],
              self.scale[0], *pairs, s.grids[2].st, self.weights, self.out, self.dump, *g.shape, g.h, int(write))

    def inputs(self, item, last):
        self.launch(item, last, True)
        return self.dump.clone()

    def start(self, item, last):
        """Corrected start, or the old field where the check rejects it. Returns the choice without a device wait."""
        self.launch(item, last, False)
        plain = self.rough[0].square().sum()
        ok = self.s.residual(self.out, item["q"]).square().sum() < plain
        return torch.where(ok, self.out, last["phi"]), ok


def loss_fn(model, x, base, target, weight):
    """Squared error of the scattered light over that of the plain start, plus a small log term for dim cells.

    The floor of (1%)^2 keeps frames that need no correction from dominating."""
    log = model(x)
    plain = (weight*(base-target)**2).sum()+1e-4*(weight*target**2).sum()
    main = (weight*(base*torch.exp(log)-target)**2).sum()/plain
    want = torch.log(target.clamp_min(1e-20)/base.clamp_min(1e-20)).clamp(-REACH, REACH)
    return main+.02*((log-want)**2).mean()

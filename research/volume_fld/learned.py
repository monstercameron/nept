"""Shared per-cell correction of the start value. It never changes the equation or its fixed point. UNTESTED."""
import torch
from torch import nn

from fld import TINY, limiter, gradient2, prolong, restrict

FEATURES = 15
REACH = 2.5                 # largest log factor


def balance(a, b):
    """Bounded relative difference of nonnegative fields."""
    return (a-b)/(a+b).clamp_min(TINY)


def features(levels, q, last):
    """Dimensionless inputs. last holds phi, the phi before it, q and the extinction of the last frame.

    Returns features (cells, FEATURES), the floored start value and the squared residual of the plain start."""
    fine = levels[0]
    phi = last["phi"]
    base = phi.clamp_min(1e-3*phi.mean())
    R = gradient2(phi, fine.h).sqrt()/(fine.st*phi).clamp_min(TINY)
    diag, off = fine.terms(phi, limiter(R, fine.kind)/fine.st)
    gain, loss = q+off, diag*phi
    cols = [balance(gain, loss), balance(q, last["q"]), balance(fine.st, last["st"]),
            balance(phi, last["before"]), R/(1+R), torch.log1p(fine.st*fine.h), fine.sa/fine.st,
            q/(q+off).clamp_min(TINY)]
    # Restricted residuals carry the slow error that one cell cannot see.
    r, scale, a, b, st = gain-loss, q+loss, q, last["q"], fine.st
    for i in range(1, 4):
        r, scale, a, b, st = (restrict(v) for v in (r, scale, a, b, st))
        cols.append(prolong(r/scale.clamp_min(TINY), phi))
        if i > 1:
            cols.append(prolong(balance(a, b), phi))
    cols.append(prolong(torch.log1p(st*8*fine.h), phi))
    cols.append(balance(q.mean(), last["q"].mean()).expand_as(phi))
    x = torch.stack([c.reshape(-1) for c in cols], 1)
    return x, base, ((gain-loss)**2).sum()


class Correction(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURES, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return REACH*torch.tanh(self.net(x))[:, 0]

    @torch.no_grad()
    def start(self, levels, q, last):
        """Corrected start, or the plain one if its residual is smaller. No device wait."""
        x, base, plain = features(levels, q, last)
        phi = base*torch.exp(self(x)).view_as(base)
        return torch.where((levels[0].residual(phi, q)**2).sum() < plain, phi, last["phi"])


def loss_fn(model, x, base, target, weight):
    """Relative error of the scattered light, plus a small log term for dim cells."""
    log = model(x)
    phi = base*torch.exp(log)
    main = (weight*(phi-target)**2).sum()/(weight*target**2).sum()
    want = torch.log(target.clamp_min(TINY)/base).clamp(-REACH, REACH)
    return main+.02*((log-want)**2).mean()

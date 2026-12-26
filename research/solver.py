"""Self-supervised light transport optimizer. Arrays are [room, patch, RGB]."""
import torch
from torch import nn


def mean(x):
    return x.mean(1, keepdim=True)


def rms(x):
    return (mean(x.square()) + 1e-16).sqrt()


class NePT(nn.Module):
    """Shared nonlinear mixing rule for each room and wavelength."""
    def __init__(self, stochastic=False):
        super().__init__()
        self.stochastic = stochastic
        self.net = nn.Sequential(nn.Linear(8 if stochastic else 7, 24), nn.SiLU(),
                                 nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, r, prev, step, rho, coarse, k):
        # No patch IDs, absolute light intensities, scene IDs or reference images.
        u, v, w = rms(r), rms(prev), rms(step)
        features = torch.stack([
            mean(rho), rms(rho-mean(rho)), mean(r)/u, mean(prev)/v,
            mean(r*prev)/(u*v), mean(r*step)/(u*w), (u-v)/(u+v)
        ], -1)
        if self.stochastic:
            age = torch.full_like(features[..., :1], 1/(1+k))
            features = torch.cat((features, age), -1)
        a, b, c = self.net(features).tanh().unbind(-1)
        if self.stochastic:
            return (1 + .995*a)*r + .65*b*step + (0.5 + .8*c)*coarse
        return (1 + .65*a)*r + .65*b*step + (0.5 + .8*c)*coarse


def indirect(f, rho, emission):
    return rho * torch.bmm(f, emission)


def iterate(f, rho, direct, method, steps, rays=0, seed=0, initial=None):
    """Solve X = direct + rho F X, with optional initial reflected radiance.

    All solvers share precomputed direct illumination. In stochastic mode
    resample indirect transport each iteration, paired across methods.
    """
    prev = step = torch.zeros_like(direct)
    x = prev if initial is None else initial
    use_coarse = method not in ("bounce", "anderson")
    if use_coarse:
        scale = rho / (1 - mean(rho))
    if rays:
        gen = torch.Generator(device=f.device).manual_seed(seed)
        cdf = f.cumsum(-1).contiguous()
        cdf[..., -1] = 1.
        batch = torch.arange(len(f), device=f.device)[:, None, None]
    for k in range(steps):
        if rays:
            draws = torch.rand((*x.shape[:2], rays), device=x.device, generator=gen)
            hit = torch.searchsorted(cdf, draws, right=True)
            incoming = x[batch, hit].mean(2)
        elif callable(f):
            incoming = f(x)
        else:
            incoming = torch.bmm(f, x)
        r = direct + rho*incoming - x
        # Approximate all future bounces by assuming uniform mixing in the room.
        if use_coarse:
            coarse = scale * mean(r)
        if method == "bounce":
            change = r
        elif method == "uniform":
            change = r + coarse
        elif method == "damped":
            change = (r + coarse) / max(1, k-1)
        elif method == "anderson":
            # Anderson(1) mixes the two last fixed-point images per channel.
            diff = r - prev
            beta = mean(diff*r) / (mean(diff.square()) + 1e-16)
            change = r - beta*(step+diff) if k else r
        else:
            change = method(r, prev, step, rho, coarse, k)
        new = (x + change).clamp_min(0)
        step, prev, x = new - x, r, new
        yield x


def reference(f, rho, direct):
    """High-accuracy fixed point for evaluation only, in float64."""
    f, rho, direct = f.double(), rho.double(), direct.double()
    x = torch.zeros_like(direct)
    for k in range(1000):
        new = direct + rho * torch.bmm(f, x)
        if k % 20 == 19 and (new - x).abs().max().item() < 1e-11:
            return new.float()
        x = new
    raise RuntimeError("Reference failed to converge")


def relative(x, target):
    return x.flatten(1).norm(dim=1) / target.flatten(1).norm(dim=1).clamp_min(1e-12)


def train(data, updates, steps, rays=0, seed=0, model=None):
    f, rho, direct = data
    if model is None:
        model = NePT(stochastic=bool(rays))
    model = model.to(f.device)
    opt = torch.optim.Adam(model.parameters(), lr=.005)
    for i in range(updates):
        opt.zero_grad(set_to_none=True)
        loss = 0.
        # Only the rendering equation supervises the unrolled trajectory.
        for x in iterate(f, rho, direct, model, steps, rays, seed+i):
            residual = direct + rho*torch.bmm(f, x) - x
            loss = loss + (rms(residual)/rms(direct) + 1e-5).log().mean()
        loss = loss / steps
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if i == 0 or (i+1) % 50 == 0 or i+1 == updates:
            print(f"update {i+1:4d}   mean log residual {loss.item():.4f}", flush=True)
    return model.eval()

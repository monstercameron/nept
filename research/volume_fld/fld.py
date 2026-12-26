"""Flux-limited diffusion operator in plain PyTorch. The compiled solvers in kernels.py are checked against it.

    -div(D grad phi) + sa phi = q,   D = lam(R)/st,   R = |grad phi|/(st phi)

Fields have shape (1, 1, X, Y, Z). Lengths are in meters.
"""
import torch
import torch.nn.functional as F

SHAPE = (48, 16, 96)
H = .25
FLOOR = 1e-3/(SHAPE[2]*H)   # extinction floor for air, 1/m
TINY = 1e-20


def limiter(R, kind="lp"):
    """Levermore-Pomraning lam(R) = (coth R - 1/R)/R, or 1/3 for classical diffusion."""
    if kind == "cda":
        return torch.full_like(R, 1/3)
    s = R.clamp(max=.3)**2
    series = 1/3-s*(1/45-s*(2/945-s/4725))
    x = R.clamp(min=.3)
    return torch.where(R < .3, series, (1/torch.tanh(x)-1/x)/x)


def gradient2(phi, h):
    """Squared central gradient at cell centers, one-sided at the walls."""
    out = torch.zeros_like(phi)
    for a in (2, 3, 4):
        n = phi.shape[a]
        if n == 1:
            continue
        d = phi.diff(dim=a)/h                                   # n-1 faces
        g = torch.cat((d.narrow(a, 0, 1), d, d.narrow(a, n-2, 1)), a)
        out += (.5*(g.narrow(a, 0, n)+g.narrow(a, 1, n)))**2
    return out


class Level:
    """Medium and geometry of one grid. Coarse grids rediscretize averaged coefficients."""

    def __init__(self, st, sa, h, kind="lp", rho=0.):
        self.st, self.sa, self.h, self.kind, self.rho = st, sa, h, kind, rho
        self.wall = 2*(1+rho)/(1-rho)

    def coarse(self):
        return Level(restrict(self.st), restrict(self.sa), 2*self.h, self.kind, self.rho)

    def knudsen(self, phi):
        return gradient2(phi, self.h).sqrt()/(self.st*phi).clamp_min(TINY)

    def D(self, phi):
        return limiter(self.knudsen(phi), self.kind)/self.st

    def terms(self, phi, D=None):
        """diag, off with A(phi) = diag*phi - off. D is taken from phi unless it is frozen."""
        D = self.D(phi) if D is None else D
        diag, off = self.sa.clone(), torch.zeros_like(phi)
        for a in (2, 3, 4):
            n = phi.shape[a]
            if n > 1:
                lo, hi = (0, n-1), (1, n-1)
                f = (D.narrow(a, *lo)+D.narrow(a, *hi))*(.5/self.h**2)
                diag.narrow(a, *lo).add_(f)
                diag.narrow(a, *hi).add_(f)
                off.narrow(a, *lo).add_(f*phi.narrow(a, *hi))
                off.narrow(a, *hi).add_(f*phi.narrow(a, *lo))
            for i in (0, n-1):
                diag.narrow(a, i, 1).add_(self.leak(D.narrow(a, i, 1)))
        return diag, off

    def leak(self, D):
        """Outward wall flux over phi*h: phi/2 at a black wall, in series with half a cell."""
        return 1/(self.h*(self.wall+self.h/(2*D.clamp_min(TINY))))

    def apply(self, phi, D=None):
        diag, off = self.terms(phi, D)
        return diag*phi-off

    def residual(self, phi, q, D=None):
        return q-self.apply(phi, D)


def restrict(x):
    return F.avg_pool3d(x, 2)


def prolong(x, like):
    return F.interpolate(x, size=like.shape[2:], mode="trilinear", align_corners=False)


def hierarchy(st, sa, h=H, kind="lp", rho=0.):
    levels = [Level(st, sa, h, kind, rho)]
    while all(n % 2 == 0 for n in levels[-1].st.shape[2:]):
        levels.append(levels[-1].coarse())
    return levels


def cold(q, h=H):
    return (1e-6*h*q.mean()).expand_as(q).clone()


def relative_residual(level, phi, q):
    return (level.residual(phi, q).norm()/q.norm().clamp_min(TINY)).item()

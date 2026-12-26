"""Procedural moving plumes and lamps. Every scene is a pure function of kind, seed and frame. UNTESTED."""
import math
import random

import torch

from fld import FLOOR, H, SHAPE

FPS = 30
FRAMES = 16
OFF = 8                     # first frame without the flash
SIZE = tuple(n*H for n in SHAPE)

TRAIN = [(k, s) for s in (101, 102) for k in ("thick", "thin", "transition", "flash_off")]
VALID = [("thick", 201), ("transition", 202), ("flash_off", 203)]
HELDOUT = [("thick", 9001), ("thin", 9002), ("transition", 9003), ("flash_off", 9004), ("jet", 9005),
           ("sharp", 9006)]


def centers(device, dtype=torch.float32):
    axes = [(torch.arange(n, device=device, dtype=dtype)+.5)*H for n in SHAPE]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)


class Scene:
    def __init__(self, kind, seed, device, scale=1.):
        self.kind, self.seed, self.device, self.scale = kind, seed, device, scale
        r = random.Random(f"{kind}/{seed}")
        self.x = centers(device)
        self.albedo = r.uniform(.85, .97)
        self.peak = {"thick": r.uniform(5, 9), "thin": r.uniform(.1, .3)}.get(kind, r.uniform(3, 7))*scale
        X, Y, Z = SIZE
        at = [X*r.uniform(.35, .65), .8, Z*r.uniform(.3, .7)]
        wind = [r.uniform(-.8, .8), 0, r.uniform(-1.5, 1.5)]
        self.puffs = [dict(p=[at[0]+r.gauss(0, .8), at[1]+r.uniform(0, 1.2), at[2]+r.gauss(0, 1.4)],
                           v=[wind[0]+r.gauss(0, .5), r.uniform(.4, 1.3), wind[2]+r.gauss(0, .7)],
                           size=r.uniform(.45, .85), grow=r.uniform(.2, .7)) for _ in range(6)]
        self.modes = [([r.gauss(0, 3.2) for _ in range(3)], r.uniform(0, 2*math.pi), r.uniform(-3, 3))
                      for _ in range(20)]
        self.at, self.wind, self.phase = at, wind, r.uniform(0, 6)
        # Four ceiling points stand in for a strip. The flash sits beside the plume.
        self.strip = [dict(p=[X*.5, Y-.3, Z*(i+.5)/4], power=r.uniform(20, 40)) for i in range(4)]
        side = r.choice((-1, 1))
        flash = [min(max(at[0]+side*1.9, .5), X-.5), 1.4, at[2]+r.uniform(-1, 1)]
        self.flash = dict(p=flash, power=r.uniform(300, 600))
        self.spot = dict(p=[X*.5, 1.6, .5], power=r.uniform(200, 400), axis=[0, 0, 1], cone=(.90, .97))

    def field(self, values):
        return torch.tensor(values, device=self.device, dtype=torch.float32)

    def noise(self, t):
        k = self.field([m[0] for m in self.modes])
        phase = self.field([m[1]+m[2]*t for m in self.modes])
        drift = self.field(self.wind)*t
        return torch.cos((self.x-drift)@k.T+phase).sum(-1)/math.sqrt(len(self.modes)/2)   # unit variance

    def body(self, t):
        if self.kind == "jet":     # A meandering sheet that widens along z. Missing from training.
            z = self.x[..., 2]
            mid = self.at[0]+.7*torch.sin(.7*z-3*t+self.phase)
            wide = .3+.05*z
            high = 1.2+.05*z
            front = torch.sigmoid(3*(self.at[2]+4+3*t-z))
            return front*torch.exp(-((self.x[..., 0]-mid)/wide)**2/2-((self.x[..., 1]-high)/.7)**2/2)
        out = torch.zeros(SHAPE, device=self.device)
        for p in self.puffs:
            c = self.field([a+b*t for a, b in zip(p["p"], p["v"])])
            c[1] = c[1].clamp(max=SIZE[1]-.5)
            s = p["size"]+p["grow"]*t
            out += torch.exp(-((self.x-c)**2).sum(-1)/(2*s*s))
        return out

    def block(self, t):
        """Stress case: a dense block with a clear channel. One-cell edges that jump as it moves at 3 m/s."""
        d = (self.x-self.field([self.at[0], 1.5, self.at[2]-.8+3*t])).abs()
        solid = (d <= self.field([1.5, 1., 2.5])).all(-1)
        channel = (d[..., 0] < .38) & (d[..., 1] < .38)
        return (solid & ~channel).float()

    def medium(self, frame):
        """Extinction and absorption, 1/m."""
        t = frame/FPS
        if self.kind == "sharp":
            st = (self.peak*self.block(t)).clamp_min(FLOOR)[None, None]
            return st, (1-self.albedo)*st
        d = ((self.body(t)*(1+.3*self.noise(t))-.12)/.5).clamp(0, 1)
        d = d*d*(3-2*d)
        peak = self.peak
        if self.kind == "transition":      # Dense smoke clears by a factor of 40 over the sequence.
            peak *= 40**(-frame/(FRAMES-1))
        st = (peak*d).clamp_min(FLOOR)[None, None]
        return st, (1-self.albedo)*st

    def lamps(self, frame):
        lamps = list(self.strip)
        if self.kind == "jet":
            lamps.append(self.spot)
        elif self.kind != "flash_off" or frame < OFF:
            lamps.append(self.flash)
        return lamps

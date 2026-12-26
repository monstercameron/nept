"""Records, error measures and lookups shared by the mover bounce scripts."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LO = np.array([-7.3, -1.2, -2.4], np.float32)
HI = np.array([7.3, 2.55, 29.6], np.float32)
CENTER = np.array([0, .745, 13.6], np.float32)
AXES = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]], np.float32)
ALL_OFF = 0xfff


def load(path):
    """Positions, normals and two independent halves shaped (n, 13, 3)."""
    a = np.fromfile(path, '<f4').reshape(-1, 84)
    if not np.isfinite(a).all():
        raise ValueError(f'Non-finite record in {path}')
    return a[:, :3], a[:, 3:6], a[:, 6:45].reshape(-1, 13, 3), a[:, 45:].reshape(-1, 13, 3)


def notes(path):
    """Per point: paths, then fractions of misses, back faces, prop hits, capped links, close hits."""
    return np.fromfile(path, '<f4').reshape(-1, 6)


def live_circuits(mask):
    return [k for k in range(12) if not mask >> k & 1]


def ceiling(channels, mask=0):
    """Sum the live circuits. All off is an exact zero, with no network or grid residue."""
    return channels[:, live_circuits(mask)].sum(axis=1)


def compare(guess, truth, floor=.01):
    """Pooled relative RMS and the median per-point relative RGB error.

    Points darker than `floor` times the RMS truth have no meaningful ratio.
    They stay in the RMS and are counted as dark. `scale` is the least-squares
    brightness factor, so a normalization mistake shows up on its own.
    """
    guess, truth = (np.asarray(a, np.float64).reshape(-1, 3) for a in (guess, truth))
    error = np.linalg.norm(guess - truth, axis=1)
    size = np.linalg.norm(truth, axis=1)
    power = np.sqrt(np.mean(size**2))
    if not power:
        return dict(n=len(size), dark=len(size), absolute=float(np.sqrt(np.mean(error**2))))
    lit = size > floor * power
    ratio = error[lit] / size[lit]
    return dict(n=len(size), dark=int((~lit).sum()), rms=float(np.sqrt(np.mean(error**2)) / power),
                median=float(np.median(ratio)), p95=float(np.percentile(ratio, 95)),
                scale=float((guess * truth).sum() / (guess**2).sum()) if guess.any() else 0.)


def report(row):
    if 'rms' not in row:
        return f"dark reference, absolute RMS {row['absolute']:.2e}"
    return (f"{100*row['rms']:7.1f} / {100*row['median']:.1f}%   p95 {100*row['p95']:.1f}%   "
            f"scale {row['scale']:.3f}   dark {row['dark']}/{row['n']}")


def encode(p, n):
    """The proposal's 36 inputs, after clamping to the training box."""
    q = (np.clip(p, LO, HI) - CENTER) / 4
    parts = [q / 4]
    for k in (1, 2, 4, 8, 16):
        parts += [np.sin(q * k * np.pi / 2), np.cos(q * k * np.pi / 2)]
    return np.concatenate(parts + [n], axis=1).astype(np.float32)


def blend_axes(six, n):
    """Ambient-cube blend of six directional values. Weights are squared normal components."""
    side = np.stack([np.where(n[:, k] >= 0, 2*k, 2*k + 1) for k in range(3)], 1)
    picked = np.take_along_axis(six, side.reshape(len(n), 3, *[1]*(six.ndim - 2)), axis=1)
    weight = (n**2).reshape(len(n), 3, *[1]*(six.ndim - 2))
    return (picked * weight).sum(axis=1)


class Grid:
    """Trilinear probes with six directions. Skips probes buried in walls or furniture."""
    def __init__(self, values, valid, size):
        self.size = np.array(size)
        self.values = values.astype(np.float16)  # The proposed runtime format.
        self.valid = valid

    @classmethod
    def read(cls, path):
        info = json.loads(path.with_suffix('.json').read_text())
        _, _, a, b = load(path)
        q = notes(path.with_suffix('.notes')).reshape(-1, 6, 6).mean(axis=1)
        return cls(((a + b) / 2)[:, :12].reshape(-1, 6, 12, 3), (q[:, 1] < .02) & (q[:, 2] < .25), info['grid'])

    def __call__(self, p, n):
        cell = (np.clip(p, LO, HI) - LO) / (HI - LO) * (self.size - 1)
        low = np.minimum(cell.astype(int), self.size - 2)
        t = cell - low
        total = np.zeros((len(p), 12, 3))
        mass = np.zeros(len(p))
        fallback = np.zeros_like(total)
        for corner in range(8):
            o = np.array([corner & 1, corner >> 1 & 1, corner >> 2])
            i = low + o
            w = np.where(o, t, 1 - t).prod(axis=1)
            j = i[:, 0] + self.size[0] * (i[:, 1] + self.size[1] * i[:, 2])
            value = blend_axes(self.values[j].astype(np.float32), n)
            fallback += w[:, None, None] * value
            w = w * self.valid[j]
            total += w[:, None, None] * value
            mass += w
        good = mass > 1e-4
        return np.where(good[:, None, None], total / np.maximum(mass, 1e-4)[:, None, None], fallback)

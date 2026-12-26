"""NumPy port of the packed cloth network in src/range/nedo.wgsl (passes cs_nedo_encode to cs_nedo_scale_and_apply)."""
import hashlib
from pathlib import Path

import numpy as np

CHECKPOINT = Path(__file__).resolve().parents[2] / "public" / "range" / "nedo" / "nedo-2026-12-08.bin"
SHA256 = "0c3a716db9fceccf45c888570f2e94dba138d31b0253533fa954d9e00ef77095"
MATRICES = dict(W1=(0, 96, 9), W2=(576, 96, 96), P=(5280, 96, 96), W3=(9984, 384, 96), W4=(28800, 96, 384),
                D1=(47328, 96, 96), S1=(52324, 96, 96))  # word offset, outputs, inputs; half precision
BIASES = dict(B1=(480, 96), B2=(5184, 96), BP=(9888, 96), B3=(28416, 384), B4=(47232, 96), BD1=(51936, 96),
              BD2=(52320, 3), BS1=(56932, 96), BS2=(57316, 3))
HEADS = dict(D2=52032, S2=57028)  # 3 x 96, single precision
EPS, TINY = np.float32(1e-5), np.float32(1e-30)
# Cloth settings of src/range/banners.js, in metres: start, smallest and largest log step, longest step per iteration.
LOG_START, LOG_MIN, LOG_MAX, MAX_STEP = -7.6, -14., -5.4, .008


def half(x):
    """The shader stores activations between passes in half precision."""
    return x.astype(np.float16).astype(np.float32)


def silu(x):
    return x / (1 + np.exp(-np.clip(x, -20, 20)))


def gelu(x):  # the shader's tanh form, not the exact one used in training
    x = np.clip(x, -12, 12)
    return .5 * x * (1 + np.tanh(.7978845608 * (x + .044715 * x * x * x)))


def normalise(x):
    m = x.mean(1, keepdims=True)
    return (x - m) / np.sqrt(np.maximum((x * x).mean(1, keepdims=True) - m * m, 0) + EPS)


def soft_clip(x):
    return 10 * np.tanh(x * .1)


def free_rms(g, pinned):
    peak = np.abs(g).max()
    square = ((g / (peak if peak > 0 else 1))**2).sum() / max(3 * (~pinned).sum(), 1)
    return max(peak * np.sqrt(max(square, TINY)), TINY)


class Nedo:
    """scramble: seed that shuffles the entries inside every matrix. Shape and value distribution stay the same."""

    def __init__(self, scramble=None):
        raw = CHECKPOINT.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA256:
            raise ValueError("Unexpected checkpoint")
        f16, f32 = np.frombuffer(raw, "<f2", offset=32), np.frombuffer(raw, "<f4", offset=32)
        self.w = {}
        for name, (at, out, inp) in MATRICES.items():  # word[k * out + c] = (W[c, 2k], W[c, 2k + 1])
            pairs = (inp + 1) // 2
            w = f16[2 * at:2 * (at + pairs * out)].reshape(pairs, out, 2).transpose(1, 0, 2).reshape(out, 2 * pairs)
            self.w[name] = w[:, :inp].astype(np.float32)
        for name, at in HEADS.items():
            self.w[name] = f32[at:at + 288].reshape(3, 96).copy()
        if scramble is not None:
            rng = np.random.default_rng(scramble)
            for name, w in self.w.items():
                self.w[name] = rng.permutation(w.ravel()).reshape(w.shape)
        self.b = {name: f32[at:at + n].copy() for name, (at, n) in BIASES.items()}
        self.macs = sum(self.w[k].size for k in ("W1", "W2", "P", "W3", "W4", "D1", "D2"))  # per vertex and pass

    def __call__(self, x, nbr, ptr):
        """x: n x 9 clipped features. nbr, ptr: neighbour rows that include the vertex itself.

        Returns the direction (n x 3) and the change of the shared log step (3).
        """
        w, b = self.w, self.b
        lin = lambda v, m, c: v @ w[m].T + b[c]
        h = lin(silu(lin(x.astype(np.float32), "W1", "B1")), "W2", "B2")
        v, h = half(normalise(h)), half(h)
        mean = np.add.reduceat(v[nbr], ptr[:-1], axis=0) / np.diff(ptr)[:, None].astype(np.float32)
        r = h + lin(mean, "P", "BP")
        out = normalise(r + lin(gelu(lin(normalise(r), "W3", "B3")), "W4", "B4"))
        direction = np.tanh(lin(silu(lin(out, "D1", "BD1")), "D2", "BD2"))
        # Mean over vertices in fixed point, summed in tiles of four like the shader.
        tiles = np.add.reduceat(np.clip(out, -16, 16), np.arange(0, len(out), 4), axis=0)
        pool = (np.round(tiles * 32768).astype(np.int64).sum(0) / 32768 / len(out)).astype(np.float32)
        z = lin(silu(lin(pool[None], "S1", "BS1")), "S2", "BS2")[0]
        return direction, 2 * np.tanh(z * .5) - 1

"""Fixed-step mixed training in plain NumPy, plus the stored-point and probe-grid rivals.

python learn.py <data tag> <output name> --arm mixed-dim --seed 1 --steps 40000
"""
import argparse, base64, json, time
import numpy as np
from common import HERE, Grid, ceiling, compare, encode, load, report

SIZES = (36, 64, 64, 64, 36)
ARMS = {'surface': (('s1', 's2'), False), 'air': (('a1', 'a2'), False),
        'mixed': (('s1', 's2', 'a1', 'a2'), False), 'mixed-dim': (('s1', 's2', 'a1', 'a2'), True)}


class Net:
    def __init__(self, rng, scale):
        self.scale = np.asarray(scale, np.float32).reshape(36)
        self.weights = []
        for a, b in zip(SIZES, SIZES[1:]):
            self.weights += [rng.normal(0, 1 / np.sqrt(a), (b, a)).astype(np.float32), np.zeros(b, np.float32)]

    @property
    def count(self):
        return sum(w.size for w in self.weights)

    def forward(self, x):
        tape = []
        for i in range(0, 6, 2):
            z = x @ self.weights[i].T + self.weights[i+1]
            gate = 1 / (1 + np.exp(-np.clip(z, -60, 60)))
            tape.append((x, z, gate))
            x = z * gate
        z = x @ self.weights[6].T + self.weights[7]
        tape.append((x, z, None))
        return np.logaddexp(0, z).astype(z.dtype) * self.scale, tape

    def backward(self, tape, slope):
        """Gradients of a scalar loss, given its derivative at the output."""
        x, z, _ = tape[3]
        d = slope * self.scale / (1 + np.exp(-np.clip(z, -60, 60)))
        grads = [d.T @ x, d.sum(axis=0)]
        for i in (2, 1, 0):
            d = d @ self.weights[2*i + 2]
            x, z, gate = tape[i]
            d = d * (gate + z * gate * (1 - gate))
            grads = [d.T @ x, d.sum(axis=0)] + grads
        return grads

    def __call__(self, p, n):
        return self.forward(encode(p, n))[0].reshape(-1, 12, 3)


def loss_and_slope(guess, target, weight):
    """Weighted mean squared error over circuits and colors."""
    diff = guess - target
    return float(np.mean(weight * diff**2)), 2 * weight * diff / diff.size


def train(groups, dim, seed, steps, batch=4096, rate=3e-3, log=print):
    """Draw equally from surface and air on every step. No clock enters the result."""
    rng = np.random.default_rng(seed)
    pools = []
    for sets in groups:
        rows = [load(path) for path in sets]
        p, n, a, b = (np.concatenate(v) for v in zip(*rows))
        pools.append((encode(p, n), a[:, :12].reshape(-1, 36), b[:, :12].reshape(-1, 36)))
    mean = np.mean([(a + b).mean(axis=0) / 2 for _, a, b in pools], axis=0)
    power = np.mean([np.mean(a * b) for _, a, b in pools])  # Noise in the two halves is independent.
    net = Net(rng, np.maximum(mean, 1e-6))
    first = [np.zeros_like(w) for w in net.weights]
    second = [np.zeros_like(w) for w in net.weights]
    start, history = time.perf_counter(), []
    share = batch // len(pools)
    for step in range(1, steps + 1):
        x, target, guide = [], [], []
        for data, a, b in pools:
            i = rng.integers(len(data), size=share)
            swap = rng.random((share, 1)) < .5
            x.append(data[i])
            target.append(np.where(swap, b[i], a[i]))
            guide.append(np.where(swap, a[i], b[i]))
        x, target, guide = map(np.concatenate, (x, target, guide))
        weight = np.float32(1 / power)
        if dim:
            # Relative error per lamp. Weight by the other half, so noise in
            # the target cannot pull its own weight and bias the fit dark.
            size = np.mean(guide.reshape(-1, 12, 3)**2, axis=2, keepdims=True)
            weight = (1 / (size + .05**2 * power)).repeat(3, axis=2).reshape(-1, 36).astype(np.float32)
        guess, tape = net.forward(x)
        value, slope = loss_and_slope(guess, target, weight)
        lr = rate * min(1, step / 500) * (.01 + .99 * .5 * (1 + np.cos(np.pi * step / steps)))
        for w, g, m, v in zip(net.weights, net.backward(tape, slope.astype(np.float32)), first, second):
            m += .1 * (g - m)
            v += .001 * (g * g - v)
            w -= (lr / (1 - .9**step) * m / (np.sqrt(v / (1 - .999**step)) + 1e-8)).astype(np.float32)
        if step % max(1, steps // 20) == 0:
            history.append((step, value))
            log(f'{step:6d}  loss {value:.5f}  {time.perf_counter() - start:.0f} s')
    return net, history


def export(net, path, info):
    """Layer order: output-major matrix, then biases. Twelve fixtures check any port."""
    rng = np.random.default_rng(2026)
    p = np.array([-7, -1.1, -2]) + rng.random((12, 3)) * [14, 3.5, 31]
    n = rng.normal(size=(12, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    flat = np.concatenate([w.ravel() for w in net.weights]).astype('<f4')
    path.write_text(json.dumps(dict(
        format='nept-mover-bounce-1', sizes=SIZES, scale=net.scale.tolist(),
        weights=base64.b64encode(flat.tobytes()).decode(), **info,
        fixtures=dict(p=p.tolist(), n=n.tolist(), lamps=net(p.astype(np.float32), n.astype(np.float32)).tolist()))))


def restore(path):
    data = json.loads(path.read_text())
    net = Net(np.random.default_rng(0), data['scale'])
    flat = np.frombuffer(base64.b64decode(data['weights']), '<f4')
    at = 0
    for i, w in enumerate(net.weights):
        net.weights[i] = flat[at:at + w.size].reshape(w.shape).copy()
        at += w.size
    if at != len(flat):
        raise ValueError('Unexpected weight count')
    return net


class Stored:
    """Inverse-square blend of the nearest baked points in position and normal."""
    def __init__(self, paths, limit=48000):
        p, n, a, b = (np.concatenate(v) for v in zip(*map(load, paths)))
        keep = np.random.default_rng(7).permutation(len(p))
        self.p, self.n, self.y = p[keep], n[keep], ((a + b) / 2)[keep, :12]
        held = min(1000, len(p) // 10)
        tune = self.p[:held], self.n[:held], self.y[:held]
        self.p, self.n, self.y = (v[held:held + limit] for v in (self.p, self.n, self.y))
        trials = [(compare(ceiling(self(*tune[:2], turn, k)), ceiling(tune[2]))['rms'], turn, k)
                  for turn in (.3, 1, 3) for k in (4, 8, 16)]
        _, self.turn, self.k = min(trials)

    def __call__(self, p, n, turn=None, k=None):
        turn, k = turn or self.turn, k or self.k
        keys = np.concatenate([self.p, turn * self.n], 1)
        square = (keys**2).sum(axis=1)
        out = np.empty((len(p), 12, 3), np.float32)
        for s in range(0, len(p), 256):
            q = np.concatenate([p[s:s+256], turn * n[s:s+256]], 1)
            d = np.maximum(0, (q**2).sum(axis=1)[:, None] + square - 2 * q @ keys.T)
            i = np.argpartition(d, k, axis=1)[:, :k]
            w = 1 / (np.take_along_axis(d, i, 1) + 1e-4)
            out[s:s+256] = np.einsum('ij,ijcd->icd', w / w.sum(axis=1, keepdims=True), self.y[i])
        return out


def evaluate(model, path):
    p, n, a, b = load(path)
    guess, truth = model(p, n), ((a + b) / 2)[:, :12]
    return {'all on': compare(ceiling(guess), ceiling(truth)), 'one on': compare(guess, truth),
            'reference halves, all on': compare(ceiling(a), ceiling(b)),
            'reference halves, one on': compare(a[:, :12], b[:, :12])}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('name')
    ap.add_argument('--arm', choices=[*ARMS, 'stored', 'grid'], default='mixed-dim')
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--steps', type=int, default=40000)
    args = ap.parse_args()
    root = HERE / 'scratch' / args.data
    out = root / (args.name + '.json')
    if out.exists():
        raise SystemExit('Choose an unused output name')
    tests = {'surface': root / 'st.bin', 'air': root / 'at.bin'}
    result = dict(arm=args.arm, seed=args.seed)
    if args.arm == 'grid':
        grid = Grid.read(root / 'grid.bin')
        result.update(valid=float(grid.valid.mean()), bytes=int(np.prod(grid.size)) * 6 * 12 * 8)
        models = dict.fromkeys(tests, grid)
    elif args.arm == 'stored':
        models = {'surface': Stored([root / 's1.bin', root / 's2.bin']), 'air': Stored([root / 'a1.bin', root / 'a2.bin'])}
        result['settings'] = {k: (m.turn, m.k) for k, m in models.items()}
    else:
        names, dim = ARMS[args.arm]
        groups = [g for g in ([root / (n + '.bin') for n in names if n[0] == kind] for kind in 'sa') if g]
        net, history = train(groups, dim, args.seed, args.steps)
        info = dict(arm=args.arm, seed=args.seed, steps=args.steps,
                    data={n: json.loads((root / (n + '.json')).read_text()) for n in names})
        export(net, root / (args.name + '-net.json'), info)
        result.update(steps=args.steps, history=history)
        models = dict.fromkeys(tests, net)
    result['tests'] = {kind: evaluate(models[kind], path) for kind, path in tests.items()}
    out.write_text(json.dumps(result, indent=2))
    for kind, rows in result['tests'].items():
        for key, row in rows.items():
            print(f'{kind:8} {key:26} {report(row)}')

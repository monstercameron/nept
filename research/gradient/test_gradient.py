"""CPU checks: unbiased replay, exact energy maths, guard, and C++/torch agreement."""
import unittest

import numpy as np
import torch

import native
from data import box, capture, problem
from model import Smoother, Solver, coarsen
from native import config
from scenes import TEST, room
from train import tensors


def small(spp=4, size=48, seed=1003):
    return capture(room(seed), size, size, spp, 5)[0]


def dense(p):
    """Assembles A and b directly from the energy definition."""
    h, w = p["a"].shape
    A, b = np.diag(p["a"].astype(np.float64).ravel()), (p["a"][..., None]*p["P"]).astype(np.float64).reshape(-1, 3)
    for y in range(h):
        for x in range(w):
            i = y*w+x
            for ok, j, wt, g in ((x+1 < w, i+1, p["wx"], p["Gx"]), (y+1 < h, i+w, p["wy"], p["Gy"])):
                if ok:
                    k = float(wt[y, x])
                    A[i, i] += k
                    A[j, j] += k
                    A[i, j] -= k
                    A[j, i] -= k
                    b[j] += k*g[y, x]
                    b[i] -= k*g[y, x]
    return A, b


class Sampling(unittest.TestCase):
    def test_replayed_differences_match_plain_path_tracing(self):
        """Mean correlated difference equals the difference of independent images."""
        s, n = TEST["spheres"](), 24
        pos, nrm, _, _ = native.gbuffer(s, n, n)
        p = problem(native.sample(s, pos, nrm, 3000, 1, True), 3000)
        t = native.sample(s, pos, nrm, 12000, 2, False)
        ref = t[..., :3]/12000
        noise = np.sqrt((t[..., 3]/12000-(ref**2).sum(-1)).clip(0)/3/12000)
        for g, d, a, b in ((p["Gx"][:, :-1], ref[:, 1:]-ref[:, :-1], noise[:, 1:], noise[:, :-1]),
                           (p["Gy"][:-1], ref[1:]-ref[:-1], noise[1:], noise[:-1])):
            z = (g-d).mean(-1)/np.sqrt(a*a+b*b+1e-12)
            self.assertLess(abs(z.mean()), .25)
            self.assertLess(np.sqrt((z*z).mean()), 1.7)

    def test_replay_is_much_quieter_than_independent_differences(self):
        s, n = room(1001), 32
        pos, nrm, _, _ = native.gbuffer(s, n, n)
        t = native.sample(s, pos, nrm, 64, 1, True).astype(float)/64
        replay = np.median(t[..., 16]-(t[..., 4:7]**2).sum(-1))
        separate = 2*np.median(t[..., 3]-(t[..., :3]**2).sum(-1))
        self.assertLess(replay, .2*separate)

    def test_weights_depend_only_on_the_samples(self):
        import inspect
        self.assertEqual(list(inspect.signature(problem).parameters)[:2], ["tally", "spp"])
        p = small()
        for k in ("a", "wx", "wy"):
            self.assertTrue(np.isfinite(p[k]).all() and p[k].min() >= 0)
        self.assertGreater(p["wx"][:, :-1].max()/p["wx"][:, :-1].min(), 10)

    def test_box_filter(self):
        v = np.random.default_rng(0).random((9, 11))
        self.assertAlmostEqual(box(v, 2)[4, 5], v[2:7, 3:8].mean())
        self.assertAlmostEqual(box(v, 1)[0, 0], v[:2, :2].mean())


class Solving(unittest.TestCase):
    def test_minimizer_matches_dense_solve(self):
        p = small(size=24)
        A, b = dense(p)
        x = np.linalg.solve(A, b).reshape(24, 24, 3)
        self.assertLess(np.abs(native.minimizer(p)-x).max()/np.abs(x).max(), 1e-5)

    def test_gap_and_energy_agree(self):
        p = small(size=24)
        x, r = native.minimizer(p), native.solve(p, p["P"], 1, config("jacobi"), trace=True)
        base = native.solve(p, x, 1, config("jacobi"), trace=True)["energy"][0]
        self.assertAlmostEqual(native.gap(p, p["P"], x)/(r["energy"][0]-base), 1, places=3)

    def test_every_method_descends_even_with_a_bad_network(self):
        p = small()
        bad = np.random.default_rng(3).normal(0, 3, native.NET_SIZE).astype(np.float32)
        runs = dict(jacobi=(config("jacobi"), None), v01=(config(min_size=100), None),
                    v11=(config(pre=1, min_size=100), None), bad=(config("net", min_size=100), bad),
                    const=(config("net", min_size=100), Smoother().export()))
        for name, (c, net) in runs.items():
            e = native.solve(p, p["P"], 8, c, net, trace=True)["energy"]
            self.assertTrue((np.diff(e) <= 1e-6*e[0]).all(), name)
            self.assertLess(e[-1], e[0])

    def test_multigrid_beats_jacobi(self):
        p = small(size=96)
        x = native.minimizer(p)
        g = {k: native.gap(p, native.solve(p, p["P"], 6, c)["x"], x) for k, c in
             dict(j=config("jacobi"), m=config(pre=1, min_size=100)).items()}
        self.assertLess(g["m"], .05*g["j"])


class Twin(unittest.TestCase):
    def test_torch_and_native_steps_match(self):
        torch.manual_seed(4)
        p = small(size=50)                               # odd sizes appear on coarse levels
        p["X"] = native.minimizer(p)
        net = Smoother()
        for v in net.parameters():
            v.data += .3*torch.randn_like(v)
        d = tensors({k: v[None] for k, v in p.items()}, [0])
        for pre, least in ((0, 100), (1, 100), (0, 2**30)):       # the last one has a single level
            s = Solver(d["a"], d["wx"], d["wy"], least, 24, .3, .7, pre)
            x, g, state = d["P"], s.apply(d["P"]-d["X"]), None
            mine = native.solve(p, p["P"], 4, config("net", pre=pre, min_size=least, mix=.3, scale=.7),
                                net.export(), trace=True)
            with torch.no_grad():
                for k in range(4):
                    x, g, state = s.step(x, g, net, state)
                    diff = np.abs(x[0].movedim(0, -1).numpy()-mine["trail"][k]).max()
                    self.assertLess(diff/np.abs(p["P"]).max(), 2e-3, (pre, least, k))

    def test_mirrored_batches_are_the_same_problem(self):
        p = small(size=32)
        p["X"] = native.minimizer(p)
        data = {k: v[None] for k, v in p.items()}
        for flip in range(8):
            d = tensors(data, [0], flip)
            q = {k: np.ascontiguousarray(v[0].movedim(0, -1).numpy()).squeeze() for k, v in d.items()}
            self.assertLess(np.abs(native.minimizer(q)-q["X"]).max(), 1e-3*np.abs(q["X"]).max(), flip)

    def test_uniform_coarsening(self):
        one = torch.ones(1, 1, 16, 16)
        a, wx, _ = coarsen(one, one, one, 1., .5)
        self.assertTrue((a == 4).all())
        self.assertAlmostEqual(wx[0, 0, 3, 3].item(), 1., places=5)


if __name__ == "__main__":
    torch.set_num_threads(3)
    unittest.main()

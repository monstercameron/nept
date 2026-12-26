"""Checks for the robust study. Not yet run. The GPU class is skipped without CUDA.

    python -m unittest test_l1.CPU
    python -m unittest test_l1.GPU
"""
import unittest

import numpy as np
import torch

import robust
import cases
import native

SMALL = native.config(min_size=100, **robust.V22)


def small(kind="outliers", n=32):
    return cases.weighted(cases.synthetic(kind, n, 4, 3)[0], 4)


class CPU(unittest.TestCase):
    def test_transpose(self):
        r = np.random.default_rng(0)
        x, y = r.random((7, 9, 3)), [r.random((7, 9, 3)) for _ in range(2)]
        y[0][:, -1], y[1][-1] = 0, 0
        self.assertAlmostEqual(sum((a*b).sum() for a, b in zip(robust.diff(x), y)), (x*robust.diff_t(*y)).sum())

    def test_loss_limits(self):
        p, unit, _ = small()
        big, tiny = 1e4*unit, 1e-6*unit
        self.assertAlmostEqual(robust.energy(p, p["P"]*.9, big)/robust.energy(p, p["P"]*.9, None), 1, places=2)
        self.assertAlmostEqual(robust.energy(p, p["P"]*.9, tiny)/tiny/robust.energy(p, p["P"]*.9, 0), 1, places=3)

    def test_quadratic_touches_and_bounds_the_energy(self):
        p, unit, _ = small()
        r, x = np.random.default_rng(1), p["P"]
        q = robust.reweight(p, x, unit)
        gap = lambda y: robust.energy(q, y, None)-robust.energy(p, y, unit)
        for size in (.01, .1, 1.):
            y = x+size*r.standard_normal(x.shape).astype(np.float32)
            self.assertGreaterEqual(gap(y)-gap(x), -1e-5*robust.energy(p, x, unit))

    def test_energy_never_rises(self):
        p, unit, _ = small()
        trail = [p["P"]]
        robust.irls(p, [(1, unit)]*12, cfg=SMALL, trail=trail)
        e = np.array([robust.energy(p, x, unit) for x in trail])
        self.assertTrue((np.diff(e) <= 1e-6*e[0]).all())

    def test_bound_is_valid_and_tight(self):
        p, unit, _ = small()
        x = robust.optimum(p, .3*unit, unit)
        e, low = robust.energy(p, x, .3*unit), robust.lower_bound(p, x, .3*unit)
        self.assertGreaterEqual(e, low-1e-6*e)
        self.assertLess((e-low)/e, 1e-2)
        rough = robust.lower_bound(p, p["P"]+.1, .3*unit)
        self.assertLessEqual(rough, e*(1+1e-6))

    def test_three_solvers_find_the_same_l1_minimum(self):
        p, unit, _ = small(n=24)
        e = {"irls": robust.energy(p, robust.optimum(p, 1e-4*unit, unit), 0),
             "splitting": robust.energy(p, robust.admm(p, 600, 3, .3*unit, cfg=SMALL), 0),
             "primal-dual": robust.energy(p, robust.pdhg(p, 20000, 10.), 0)}
        for k, v in e.items():
            self.assertLess(v/min(e.values())-1, 2e-3, (k, e))

    def test_unit_matches_the_problem_weights(self):
        t = cases.synthetic("clean", 40, 4, 1)[0]
        p, unit, i = cases.weighted(t, 4)
        # On clean data a residual of the true image is about one unit.
        s = np.sqrt(p["a"]*((p["P"]-cases.picture(40))**2).sum(-1))/unit
        self.assertTrue(.5 < np.sqrt((s*s).mean()) < 2, s.mean())

    def test_synthetic_noise_has_zero_mean(self):
        for kind in ("outliers", "fireflies"):
            t, true, _ = cases.synthetic(kind, 32, 400, 2)
            self.assertLess(abs((t[..., :3]/400).mean()/true.mean()-1), .04, kind)

    def test_stale_history_is_rejected_when_it_does_not_dominate(self):
        p, unit, _ = small("clean")
        truth = cases.picture(32)
        stale = np.zeros((32, 32), bool)
        stale[8:16, 8:16] = True
        H = truth+3.*stale[..., None]
        q = dict(p, **robust.pack(H=H, b=.5*p["a"]))
        l2, l1 = robust.irls(cases.merge(q), [(20, None)]), robust.optimum(q, .3*unit, unit)
        err = lambda x: np.abs(x-truth)[stale].mean()
        self.assertLess(err(l1), err(l2))

    def test_projection_finds_the_same_pixel_when_nothing_moves(self):
        t, look = cases.rendered("spheres", 48, 48, 4, 1)
        p, _, info = cases.weighted(t, 4)
        q, missing = cases.add_history("spheres", 48, 48, p, info, look, 1, old_spp=64, camera=0., lamp=0.)
        self.assertLess(missing.mean(), .01)
        self.assertLess(np.abs(q["H"].mean()/p["P"].mean()-1), .2)

    def test_thin_detail_filter(self):
        v = np.zeros((9, 9))
        v[4] = 1                                                  # a line is kept, a wide block is not
        self.assertEqual(cases.tophat(v)[4, 4], 1)
        v[2:7, 2:7] = 1
        self.assertEqual(cases.tophat(v)[4, 4], 0)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class GPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import gpu
        import gpu_l1
        cls.gpu, cls.lib = gpu, gpu_l1
        cls.solver = gpu_l1.Robust(gpu_l1.kernels(), 64, 64)

    def same(self, p, plan):
        g, x = self.solver.record(self.gpu.upload(p), plan)
        x.zero_()
        g.replay()
        x, y = x.cpu().numpy(), self.lib.on_cpu(p, plan)
        self.assertLess(np.abs(x-y).max()/np.abs(y).max(), 5e-3, plan)

    def test_gpu_matches_cpu(self):
        p, unit, _ = small(n=64)
        self.same(p, ("irls", ((2, None), (1, unit), (2, .3*unit))))
        self.same(p, ("admm", 3, 1, .3*unit, 2))
        self.same(p, ("pdhg", 20, 10.))

    def test_history_matches_cpu(self):
        p, unit, _ = small(n=64)
        q = dict(p, **robust.pack(H=p["P"]*1.1, b=p["a"]*3))
        self.same(q, ("irls", ((2, 3*unit), (2, unit))))


if __name__ == "__main__":
    unittest.main()

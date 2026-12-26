"""Checks of the operator, solvers, light and correction. Not run yet. Run with unittest from this folder."""
import math
import unittest

import torch

from bench import frames, opening, play
from fld import (Multigrid, RedBlack, cold, converge, hierarchy, limiter, prolong, relative_residual, restrict)
from learned import FEATURES, Correction, features
from light import path_trace, view
from scenes import HELDOUT, TRAIN, VALID

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def lump(peak=6., n=(16, 16, 32), floor=4e-5, albedo=.9):
    """Dense ball in near vacuum with a source on one side."""
    x, y, z = torch.meshgrid(*(torch.arange(k, device=DEV, dtype=torch.float64) for k in n), indexing="ij")
    r2 = (x-7.5)**2+(y-7.5)**2+(z-15.5)**2
    st = (peak*(r2 < 25)).clamp_min(floor)[None, None]
    return st, (1-albedo)*st, albedo*st*(torch.exp(-.5*x)+.01)[None, None]


class Operator(unittest.TestCase):
    def test_limiter(self):
        R = torch.logspace(-6, 8, 600, dtype=torch.float64)
        lam = limiter(R)
        self.assertAlmostEqual(lam[0].item(), 1/3, 9)
        self.assertLess((lam*R).max().item(), 1)                      # flux never exceeds fluence
        self.assertAlmostEqual((lam*R)[-1].item(), 1, 6)
        self.assertTrue((lam.diff() <= 0).all())
        near = limiter(torch.tensor([.3-1e-9, .3+1e-9], dtype=torch.float64))
        self.assertLess((near[0]-near[1]).abs().item(), 1e-7)

    def test_energy_balance(self):
        """At the solution, power in equals absorption plus wall loss."""
        st, sa, q = lump()
        phi, info = converge(st, sa, q)
        self.assertTrue(info["converged"], info)
        level = hierarchy(st, sa)[0]
        D, lost = level.D(phi), 0.
        for a in (2, 3, 4):
            for i in (0, phi.shape[a]-1):
                lost += (phi.narrow(a, i, 1)*level.leak(D.narrow(a, i, 1))).sum()
        self.assertAlmostEqual((((sa*phi).sum()+lost)/q.sum()).item(), 1, 6)

    def test_classical_point_source(self):
        """Compare with P exp(-k r)/(4 pi D r) away from the source cell and walls."""
        h, st = .25, torch.ones(1, 1, 32, 32, 32, dtype=torch.float64, device=DEV)
        q = torch.zeros_like(st)
        q[0, 0, 16, 16, 16] = 1/h**3
        phi, info = converge(st, .5*st, q, kind="cda")
        self.assertTrue(info["converged"], info)
        for n in (5, 6, 7):
            want = 3*math.exp(-math.sqrt(1.5)*n*h)/(4*math.pi*n*h)
            self.assertLess(abs(phi[0, 0, 16+n, 16, 16].item()/want-1), .05)

    def test_transfer(self):
        x = torch.rand(1, 1, 8, 4, 12, dtype=torch.float64)
        self.assertAlmostEqual(restrict(x).mean().item(), x.mean().item(), 12)
        one = torch.ones_like(x)
        torch.testing.assert_close(prolong(restrict(one), x), one)


class Solvers(unittest.TestCase):
    methods = RedBlack(1.), RedBlack(1.6), Multigrid(), Multigrid(frozen=True)

    def test_same_solution_from_both_sides(self):
        st, sa, q = lump()
        ref, info = converge(st, sa, q)
        self.assertTrue(info["converged"], info)
        for m in self.methods:
            for start in (cold(q), torch.full_like(q, 10*ref.max().item())):
                with self.subTest(m.name, omega=m.omega, high=bool(start.max() > ref.max())):
                    phi, info = converge(st, sa, q, start, tol=1e-8, method=m)
                    self.assertTrue(info["converged"], info)
                    self.assertLess(((phi-ref).norm()/ref.norm()).item(), 1e-4)

    def test_solution_is_a_fixed_point(self):
        st, sa, q = lump()
        ref, _ = converge(st, sa, q, tol=1e-11)
        for m in self.methods:
            step = m.step(hierarchy(st, sa), ref, q)
            self.assertLess(((step-ref).norm()/ref.norm()).item(), 1e-6)

    def test_nonnegative_and_finite(self):
        for peak in (1e-3, 1., 100.):
            st, sa, q = (v.float() for v in lump(peak))
            for m in self.methods:
                for source in (q, torch.zeros_like(q)):
                    phi, levels = cold(q), hierarchy(st, sa)
                    for _ in range(10):
                        phi = m.step(levels, phi, source)
                        self.assertTrue(torch.isfinite(phi).all() and (phi >= 0).all(), (m.name, peak))

    def test_zero_source_is_dark(self):
        st, sa, q = lump()
        self.assertFalse(converge(st, sa, 0*q, q+1)[0].any())

    def test_float32_reaches_working_accuracy(self):
        st, sa, q = lump()
        ref, _ = converge(st, sa, q)
        level = hierarchy(st.float(), sa.float())[0]
        self.assertLess(relative_residual(level, ref.float(), q.float()), 1e-3)


class Light(unittest.TestCase):
    def test_single_scattering_matches_path_tracing(self):
        from fld import SHAPE
        st = torch.full((1, 1, *SHAPE), .3, device=DEV)
        un = torch.ones_like(st)
        single, = view(st, .8, un)
        want = .8*(1-math.exp(-.3*12))/(4*math.pi)
        self.assertLess((single/want-1).abs().max().item(), 1e-3)
        traced = path_trace(st, .8, un, 64, 5)
        self.assertLess(abs(traced[0].mean().item()/want-1), .01)
        self.assertGreater(traced[1].mean().item(), 0)

    def test_scenes_are_disjoint_and_repeat(self):
        sets = [{s for _, s in x} for x in (TRAIN, VALID, HELDOUT)]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        a, b = (frames("jet", 9005, DEV, 2, False) for _ in range(2))
        torch.testing.assert_close(a[1]["q"], b[1]["q"])
        self.assertTrue(all(torch.isfinite(i["q"]).all() and (i["q"] >= 0).all() for i in a))
        self.assertGreater((a[1]["st"]-a[0]["st"]).abs().max().item(), 1e-3)


class Learned(unittest.TestCase):
    def test_features_and_safety(self):
        items = frames("flash_off", TRAIN[3][1], DEV, 2)
        first, model = opening(items[0]), Correction().to(DEV)
        levels = hierarchy(items[1]["st"], items[1]["sa"])
        x, base, plain = features(levels, items[1]["q"], first)
        self.assertEqual(x.shape, (base.numel(), FEATURES))
        self.assertTrue(torch.isfinite(x).all())
        torch.nn.init.normal_(model.net[-1].weight, 0, 5)             # nonsense weights
        phi = model.start(levels, items[1]["q"], first)
        self.assertTrue(torch.isfinite(phi).all() and (phi >= 0).all())
        self.assertLessEqual((levels[0].residual(phi, items[1]["q"])**2).sum().item(), plain.item()*(1+1e-4))
        out, ms = play(items[1:], Multigrid(), 1, "learned", model, first)
        self.assertEqual((len(out), len(ms)), (1, 1))


if __name__ == "__main__":
    unittest.main()

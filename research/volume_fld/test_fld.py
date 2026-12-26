"""Checks of the operator, solvers, light and learned start. Run with unittest from this folder."""
import math
import unittest

import torch

from bench import frames, opening, play
from fld import SHAPE, cold, hierarchy, limiter, prolong, relative_residual, restrict
from kernels import Multigrid, RedBlack, Solver, converge
from learned import INPUTS, Correction, Starter
from light import path_trace, view
from scenes import HELDOUT, TRAIN, VALID

DEV = torch.device("cuda")


def lump(peak=6., n=(16, 16, 32), floor=4e-5, albedo=.9):
    """Dense ball in near vacuum with a source on one side."""
    x, y, z = torch.meshgrid(*(torch.arange(k, device=DEV, dtype=torch.float64) for k in n), indexing="ij")
    r2 = (x-7.5)**2+(y-7.5)**2+(z-15.5)**2
    st = (peak*(r2 < 25).double()).clamp_min(floor)[None, None]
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
        phi, info = converge(st, sa, q, limit=2000)
        self.assertLess(info["residual"], 1e-7)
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
        self.assertLess(info["residual"], 1e-7)
        for n in (5, 6, 7):
            want = 3*math.exp(-math.sqrt(1.5)*n*h)/(4*math.pi*n*h)
            self.assertLess(abs(phi[0, 0, 16+n, 16, 16].item()/want-1), .05)

    def test_transfer(self):
        x = torch.rand(1, 1, 8, 4, 12, dtype=torch.float64)
        self.assertAlmostEqual(restrict(x).mean().item(), x.mean().item(), 12)
        one = torch.ones_like(x)
        torch.testing.assert_close(prolong(restrict(one), x), one)


class Solvers(unittest.TestCase):
    methods = RedBlack(1.), Multigrid(), Multigrid(3, 3, .8, frozen=True)

    def solver(self, st, sa, dtype=torch.float64):
        s = Solver(st.shape[2:], DEV, dtype)
        s.medium(st.to(dtype), sa.to(dtype))
        return s

    def test_compiled_operator_matches_torch(self):
        st, sa, q = lump()
        phi = torch.rand_like(q)*q.max()
        for kind in ("lp", "cda"):
            s = Solver(st.shape[2:], DEV, torch.float64, kind)
            s.medium(st, sa)
            levels = hierarchy(st, sa, kind=kind)
            torch.testing.assert_close(s.residual(phi, q), levels[0].residual(phi, q), rtol=1e-9, atol=1e-12)
            self.assertEqual(len(levels), len(s.grids))
            for a, b in zip(levels, s.grids):
                torch.testing.assert_close(a.st, b.st)

    def test_reference_does_not_depend_on_start_or_method(self):
        st, sa, q = lump()
        ref, info = converge(st, sa, q, limit=2000)
        self.assertLess(info["residual"], 1e-7)
        noise = torch.rand_like(ref)
        for start in (ref*(.5+noise), 2*ref):
            phi, info = converge(st, sa, q, start, limit=2000)
            self.assertLess(((phi-ref).norm()/ref.norm()).item(), 1e-4, info)
        # Relaxation stalls in the clear air and stays about 1% off in smoke. It confirms the level, not the digits.
        phi, info = converge(st, sa, q, limit=20000, method=RedBlack(1.))
        self.assertLess(((st*(phi-ref)).norm()/(st*ref).norm()).item(), 2e-2, info)

    def test_solution_is_a_fixed_point(self):
        st, sa, q = lump()
        ref, _ = converge(st, sa, q, tol=1e-11, limit=2000)
        for m in self.methods:
            phi = ref.clone()
            m.steps(self.solver(st, sa), phi, q, 1)
            self.assertLess(((phi-ref).norm()/ref.norm()).item(), 1e-6, m.name)

    def test_nonnegative_and_finite(self):
        for peak in (1e-3, 1., 100.):
            st, sa, q = (v.float() for v in lump(peak))
            for m in self.methods:
                for source in (q, torch.zeros_like(q)):
                    phi, s = cold(q), self.solver(st, sa, torch.float32)
                    for _ in range(10):
                        m.steps(s, phi, source, 1)
                        self.assertTrue(torch.isfinite(phi).all() and (phi >= 0).all(), (m.name, peak))

    def test_zero_source_is_dark(self):
        st, sa, q = lump()
        self.assertFalse(converge(st, sa, 0*q, q+1)[0].any())


class Light(unittest.TestCase):
    def test_single_scattering_matches_path_tracing(self):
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
    def test_kernel_matches_training_code_and_rejects_nonsense(self):
        items = frames("flash_off", TRAIN[3][1], DEV, 2)
        last, item, model = opening(items[0]), items[1], Correction().to(DEV)
        s = Solver(SHAPE, DEV)
        s.medium(item["st"], item["sa"])
        x = Starter(s, model.packed()).inputs(item, last)
        self.assertEqual(x.shape, (last["phi"].numel(), INPUTS))
        self.assertTrue(torch.isfinite(x).all() and x[:, :5].abs().max() <= 1.001)
        for scale in (.05, 50.):
            torch.nn.init.normal_(model.net[-1].weight, 0, scale)
            starter = Starter(s, model.packed())
            starter.launch(item, last, False)
            want = last["phi"].reshape(-1)*torch.exp(model(x).detach())
            self.assertLess(((starter.out.reshape(-1)-want).norm()/want.norm()).item(), 1e-4)
        phi, ok = starter.start(item, last)
        self.assertFalse(ok)
        torch.testing.assert_close(phi, last["phi"])
        self.assertEqual(len(play([item], Multigrid(), 1, "learned", model.packed(), last)[0]), 1)


if __name__ == "__main__":
    unittest.main()

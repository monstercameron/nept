"""Checks of the objective, its guarantees and the CUDA version. Run with unittest."""
import unittest

import torch

import scenes as sc
from core import (Levels, PatchNet, exact3, minimise, phi, problem, solve, spd_solve, two_level)
from heldout import Case, network, WEIGHTS
from runtime import METHODS, Runtime

F = 2


class Doorway(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sc.res.initialize()
        cls.case = Case("doorway", 10138, F)
        cls.e = cls.case.lamp(0)
        cls.prob = cls.case.probs[None]
        cls.zero = torch.zeros_like(cls.case.rho)
        cls.r0 = cls.case.residual(cls.zero, cls.e)
        cls.ref = cls.case.converge(cls.e)
        cls.run_ = Runtime(cls.case)

    def true_phi(self, x):
        return phi(self.case.residual(x, self.e), self.prob.weight)

    def test_operator(self):
        """Row sums are one, albedo is below one, and the ray list is NOT reciprocal."""
        f = sc.dense(self.case.hits)
        torch.testing.assert_close(f.sum(1), torch.ones(len(f), device="cuda"))
        self.assertLess(self.case.rho.max().item(), 1)
        asym = ((f-f.T).norm()/f.norm()).item()
        self.assertGreater(asym, .01)       # the symmetric energy is only approximate
        torch.testing.assert_close(f[None]@self.r0, self.case.transport(self.r0), atol=1e-5, rtol=1e-4)

    def test_symmetric_energy_fails_where_residual_holds(self):
        """The continuum energy's exact line search has a different minimiser."""
        f = sc.dense(self.case.hits).double()
        rho, r = self.case.rho[0].double(), self.r0[0].double()
        x = torch.zeros_like(r)
        for _ in range(4000):
            x_new = rho*(.5*(f@x+f.T@x))+r
            done = (x_new-x).abs().max() < 1e-10
            x = x_new
            if done:
                break
        off = ((x-self.ref[0]).norm()/self.ref[0].norm()).item()
        self.assertGreater(off, 1e-4)       # minimum of the symmetrised energy
        self.assertLess(self.true_phi(self.ref).max().item(), 1e-6*self.true_phi(self.zero).min().item())

    def test_bad_directions_never_hurt(self):
        gen = torch.Generator("cuda").manual_seed(3)
        bad = {
            "random": lambda s, k: torch.randn(s.r.shape, generator=gen, device="cuda"),
            "opposite": lambda s, k: -s.r,
            "huge": lambda s, k: 1e12*s.r.flip(1),
            "zero": lambda s, k: torch.zeros_like(s.r),
            "nan": lambda s, k: torch.full_like(s.r, float("nan")),
            "inf": lambda s, k: torch.full_like(s.r, float("inf")),
            "duplicate": lambda s, k: s.p if k else self.prob.shape,
        }
        for name, rule in bad.items():
            with self.subTest(name):
                dx, r, curve = solve(self.prob, self.r0, rule, 4)
                self.assertTrue(dx.isfinite().all())
                for a, b in zip(curve, curve[1:]):
                    self.assertTrue((b <= a).all())
                # Tracked and freshly traced objective agree.
                self.assertTrue((self.true_phi(dx) <= curve[0]*(1+1e-4)).all())

    def test_objective_is_monotone_and_tracked(self):
        for rule, prob in ((exact3, self.prob), (two_level, self.case.probs["parent"])):
            trace = []
            curve = solve(prob, self.r0, rule, 4, trace=trace)[2]
            for (dx, r), c in zip(trace, curve[1:]):
                torch.testing.assert_close(self.case.residual(dx, self.e), r, atol=2e-5, rtol=1e-3)
            self.assertTrue(all((b <= a).all() for a, b in zip(curve, curve[1:])))

    def test_minimiser(self):
        gen = torch.Generator("cuda").manual_seed(1)
        q = [torch.randn(1, 500, 3, device="cuda", generator=gen) for _ in range(3)]
        r = torch.randn(1, 500, 3, device="cuda", generator=gen)
        w = torch.rand(1, 500, 3, device="cuda", generator=gen)+.1
        a = minimise(q, r, w)
        left = r-sum(a[..., i][:, None]*v for i, v in enumerate(q))
        for v in q:                          # residual orthogonal to every direction
            self.assertLess((w*left*v).sum(1).abs().max().item(), 1e-2)
        m = torch.rand(5, 3, 3, device="cuda", dtype=torch.double)
        m = m@m.mT+torch.eye(3, device="cuda", dtype=torch.double)
        b = torch.rand(5, 3, device="cuda", dtype=torch.double)
        torch.testing.assert_close(spd_solve(m, b), torch.linalg.solve(m, b[..., None])[..., 0])

    def test_clamp_and_bounce_never_increase_error(self):
        for k in range(1, 5):
            dx, r, _ = solve(self.prob, self.r0, exact3, k)
            y = dx.clamp_min(0)
            self.assertLessEqual((y-self.ref).norm(), (dx-self.ref).norm()*(1+1e-6))
            worst = (dx-self.ref).abs().amax(1)
            self.assertTrue(((dx+r-self.ref).abs().amax(1) <= worst*self.case.rho.amax(1)+1e-5).all())

    def test_one_gather_per_round_and_no_new_rays(self):
        before = self.case.hits.clone()
        for key in (None, "parent"):
            count = self.case.count
            solve(self.case.probs[key], self.r0, exact3 if key is None else two_level, 3)
            self.assertEqual(self.case.count-count, 3)
        self.assertTrue(torch.equal(before, self.case.hits))
        a = solve(self.prob, self.r0, exact3, 3)[0]
        self.assertTrue(torch.equal(a, solve(self.prob, self.r0, exact3, 3)[0]))

    def test_untrained_network_is_exact3(self):
        net = PatchNet().cuda()
        torch.testing.assert_close(solve(self.prob, self.r0, net, 3)[0], solve(self.prob, self.r0, exact3, 3)[0])

    def test_network_is_scale_free(self):
        net, _ = network("net")
        a = solve(self.prob, self.r0, net, 3)[0]
        b = solve(self.prob, 100*self.r0, net, 3)[0]
        torch.testing.assert_close(b, 100*a, rtol=1e-2, atol=1e-2)

    def test_cell_table_equals_ray_list(self):
        run = self.run_
        cells = torch.rand(run.cells, 3, device="cuda")
        out = torch.empty_like(self.zero)
        run.run("gather_cells", run.n, run.table, cells, out, run.n)
        fine = cells.repeat_interleave(F*F, 0)[None].contiguous()
        torch.testing.assert_close(out, self.case.transport(fine), rtol=1e-5, atol=1e-6)

    def test_cuda_matches_reference(self):
        run = self.run_
        for name, rule, key in (("exact3_4", exact3, None), ("net_4", "net", None), ("linearb_4", "linear", None),
                                ("net_coarseb_3", "net_coarse", "parent"), ("twolevelb_4", two_level, "parent")):
            with self.subTest(name):
                if isinstance(rule, str):
                    rule = network(rule)[0]
                rounds, bounce = METHODS[name]
                dx, r, curve = solve(self.case.probs[key], self.r0, rule, len(rounds))
                y = run.frame(self.e.contiguous(), self.zero, METHODS[name])
                want = (dx+bounce*r).clamp_min(0)
                self.assertLess(((y-want).norm()/want.norm()).item(), 2e-3)
                torch.testing.assert_close(run.b.after.float(), curve[-1].flatten().float(), rtol=.03, atol=0)
                self.assertEqual(run.b.reject.sum().item(), 0)

    def test_strict_variant(self):
        """Never negative, never clamped, and the shown image has the tracked objective."""
        run = self.run_
        dark = self.ref*torch.linspace(0, 3, run.n, device="cuda")[:, None]     # partly too bright
        for start in (self.zero, dark.contiguous()):
            before = self.true_phi(start)
            for name in ("exact3s_4", "nets_4", "cellss_1", "cellss_2"):
                with self.subTest(name):
                    y = run.frame(self.e.contiguous(), start, METHODS[name]).clone()
                    self.assertGreaterEqual(run.b.x.min().item(), 0)
                    self.assertTrue(torch.equal(y, run.b.x))
                    self.assertTrue((self.true_phi(y) <= before).all())
                    torch.testing.assert_close(self.true_phi(y), phi(run.b.r, self.prob.weight), rtol=1e-2, atol=1e-6)

    def test_cuda_rejects_a_bad_step(self):
        run, n = self.run_, self.run_.n
        run.frame(self.e.contiguous(), self.zero, METHODS["exact3_3"])
        b = run.b
        x, r, before = b.x.clone(), b.r.clone(), b.after.clone()
        b.alpha.zero_()
        b.alpha[:3] = torch.tensor([50., float("nan"), 50.], device="cuda")
        b.d.copy_(b.r)
        b.gd.copy_(b.r)
        b.value.copy_(before)
        run.run("advance", n, b.alpha, run.rho, b.r, b.d, b.gd, run.shape, run.a_shape, b.p, b.ap, b.partial3, n)
        sc.res.launch(run.k["judge"], 1, b.partial3, b.value, b.reject, b.after, run.blocks)
        run.run("commit", 3*n, b.reject, b.share, b.x, b.r, b.p, b.ap, b.z, 3*n)
        self.assertEqual(b.reject.tolist(), [1, 1, 1])
        self.assertTrue(torch.equal(b.r, r) and torch.equal(b.x, x))
        self.assertTrue(torch.equal(b.after, before))
        self.assertEqual(b.p.abs().max().item(), 0)


if __name__ == "__main__":
    unittest.main()

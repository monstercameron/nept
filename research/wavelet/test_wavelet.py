"""Exactness checks of the tables and the reduced solve. Run with unittest from this folder."""
import unittest

import torch

import deps  # noqa: F401
import scenes as sc
from heldout import Case
from wavelet import Solver, Tables, basis

F = 2


class Doorway(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sc.res.initialize()
        cls.case = Case("doorway", 10138, F, coarse=("parent",))
        cls.e = cls.case.lamp(3.).contiguous()
        cls.ref = cls.case.converge(cls.e)
        cls.tables = {k: Tables(cls.case, k) for k in ("mean", "linear")}

    def smooth(self, t, x):
        """P M x on patches."""
        c = torch.einsum("kq,cqr->ckr", t.dual, x[0].view(t.cells, t.f2, 3))
        return torch.einsum("kq,ckr->cqr", t.phi.float(), c).flatten(0, 1)[None].contiguous()

    def close(self, a, b, tol):
        self.assertLess(((a-b).norm()/b.norm()).item(), tol)

    def test_basis(self):
        for f in (2, 4, 8, 16):
            for name in ("mean", "linear", "haar", "quadratic")[:4 if f > 2 else 3]:
                phi, dual = basis(name, f)
                torch.testing.assert_close(dual@phi.float().T.to(dual.dtype), torch.eye(len(phi), dtype=dual.dtype))

    def test_table_equals_ray_list(self):
        x = torch.rand_like(self.ref)
        for t in self.tables.values():
            s, zero, w = Solver(t), torch.zeros_like(x), torch.empty_like(x)
            s.gather(s.coefficients(x), zero, zero, w, torch.empty_like(x))
            self.close(w, self.case.transport(self.smooth(t, x)), 1e-5)

    def test_direct_light_equals_ray_list(self):
        for at in (0., 3., -7.5):
            s = Solver(self.tables["linear"])
            e = self.case.lamp(at).contiguous()
            s.frame(e)
            self.close(s.direct*s.t.norm[:, None], self.case.transport(e), 1e-5)

    def test_reduced_solve_is_the_fixed_point(self):
        """The stored inverse gives the all-bounce solution of x = rho*(F e + F P M x)."""
        for name, t in self.tables.items():
            with self.subTest(name):
                x, direct = torch.zeros_like(self.ref), self.case.transport(self.e)
                for _ in range(400):
                    x = self.case.rho*(direct+self.case.transport(self.smooth(t, x)))
                self.close(Solver(t).frame(self.e), x, 1e-5)

    def test_linear_in_the_lamp_and_no_history(self):
        s = Solver(self.tables["linear"])
        a, b = self.case.lamp(0.).contiguous(), self.case.lamp(-20.).contiguous()
        x, y = s.frame(a).clone(), s.frame(b).clone()
        self.close(s.frame((.3*a+2*b).contiguous()), .3*x+2*y, 1e-5)
        self.close(s.frame(a), x, 1e-6)              # after a jump back

    def test_full_refresh_converges_to_the_reference(self):
        for name, t in self.tables.items():
            s, errors = Solver(t, every=1, again=True), []
            for _ in range(8):
                errors.append(((s.frame(self.e)-self.ref).norm()/self.ref.norm()).item())
            self.assertLess(errors[-1], 1e-5, name)
            self.assertLess(errors[1], .2*errors[0]+1e-6, name)      # one more full gather

    def test_rolling_refresh(self):
        """Refreshed rows show one exact bounce. A still lamp converges."""
        for whole in (False, True):
            s = Solver(self.tables["linear"], every=4, whole=whole)
            y = s.frame(self.e).clone()
            exact = self.case.rho*self.case.transport((self.e+s.x).contiguous())
            i = torch.arange(s.t.n, device="cuda")
            done = (i//s.unit) % 4 == 0
            self.close(y[:, done], exact[:, done], 1e-5)
            self.assertTrue(torch.equal(y[:, ~done], s.x[:, ~done].clamp_min(0)))
            for _ in range(40):
                y = s.frame(self.e)
            self.close(y, self.ref, 2e-5)

    def test_gate_forgets_after_a_jump_only(self):
        t = self.tables["linear"]
        plain, s = Solver(t), Solver(t, every=4, gate=True)
        s.reset(self.ref)
        s.frame(self.e)
        s.frame(self.case.lamp(3.5).contiguous())
        self.assertGreater(s.z.abs().max().item(), 0)            # small step, kept
        far = self.case.lamp(-60.).contiguous()
        s.frame(far)
        self.close(s.x, plain.frame(far), 1e-6)                  # jump, same as no history

    def test_all_links_equal_the_ray_list(self):
        s = Solver(self.tables["linear"], keep=self.tables["linear"].n)
        s.frame(self.e)
        self.close(s.fine, s.x-self.smooth(s.t, s.x), 1e-5)
        self.close(s.z, self.case.transport(s.fine), 1e-4)

    def test_reset_from_a_solution_stays_there(self):
        for options in (dict(every=8), dict(every=8, keep=16, again=True, gate=True)):
            s = Solver(self.tables["linear"], **options)
            s.reset(self.ref)
            for _ in range(3):
                self.close(s.frame(self.e), self.ref, 3e-5)

    def test_links_with_refresh_converge(self):
        s = Solver(self.tables["linear"], every=4, keep=16, again=True, gate=True)
        for _ in range(60):
            y = s.frame(self.e)
        self.close(y, self.ref, 3e-5)

    def test_ray_subsets_average_to_the_full_correction(self):
        s = Solver(self.tables["linear"], sample=8)
        total = torch.zeros_like(self.ref)
        for _ in range(8):
            total += s.frame(self.e)
        exact = self.case.rho*self.case.transport((self.e+s.x).contiguous())
        self.assertLess((total/8-exact).norm(), .01*(s.x-exact).norm())


if __name__ == "__main__":
    unittest.main()

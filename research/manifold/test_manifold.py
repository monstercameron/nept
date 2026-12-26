import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes import HALF, K, SCENES, cfg, learned, problems, residual, run, verify
from tracer import height, trace


class Geometry(unittest.TestCase):
    def test_jacobians_match_finite_differences(self):
        rng = np.random.default_rng(1)
        for name in SCENES:
            p = problems(name, 8, 4, 11)
            X = rng.uniform(-1, 1, (p["n"], 2 * p["k"]))
            for kind in (0, 1, 2):
                C, J = residual(p, X, kind)
                for a in range(2 * p["k"]):
                    e = np.zeros(2 * p["k"])
                    e[a] = 1e-6
                    up, dn = residual(p, X + e, kind)[0], residual(p, X - e, kind)[0]
                    use = (np.abs(up - dn).max(1) < 1e-2) & (np.abs(C).max(1) > 0)
                    self.assertGreater(use.mean(), .5)
                    np.testing.assert_allclose(((up - dn) / 2e-6)[use], J[use][:, :, a], atol=2e-5, rtol=2e-5)

    def test_constraint_is_the_gradient_of_optical_path_length(self):
        rng = np.random.default_rng(2)
        for name, d in SCENES.items():
            p = problems(name, 4, 1, 12)
            X = rng.uniform(-1, 1, (p["n"], 2 * p["k"]))
            C, J = residual(p, X)
            np.testing.assert_allclose(J, J.transpose(0, 2, 1), atol=1e-12)

            def length(i, x):
                P = [p["D"][i]] + [np.array([x[2 * v], x[2 * v + 1], height(p["s"][i, s], x[2 * v], x[2 * v + 1])])
                                   for v, s in enumerate(d["surf"])] + [p["L"][i]]
                return sum(n * np.linalg.norm(b - a) for n, a, b in zip(d["n"], P, P[1:]))

            for i in range(p["n"]):
                g = [(length(i, X[i] + e) - length(i, X[i] - e)) / 2e-6 for e in 1e-6 * np.eye(2 * p["k"])]
                np.testing.assert_allclose(g, C[i], atol=1e-8)

    def test_flat_mirror_and_flat_water_have_the_textbook_solution(self):
        p = problems("mirror", 1, 1, 0)
        p["s"][..., 1:] = 0
        p["D"], p["L"] = np.array([[-.5, 0, 1.]]), np.array([[1., 0, 2.]])
        X, ok, _, _ = run(p, cfg(solver=1), 1, np.random.default_rng(0))
        np.testing.assert_allclose(X[0, 0], [0, 0], atol=1e-5)
        p = problems("water", 1, 1, 0)
        p["s"][..., 1:] = 0
        p["D"], p["L"] = np.array([[-.5, 0, -1.]]), np.array([[1., 0, 3.]])
        X, ok, _, _ = run(p, cfg(solver=2), 1, np.random.default_rng(0))
        code, P, _, err = verify(p, X, ok)
        x = P[0, 0, 0]
        s1, s2 = (x + .5) / np.hypot(x + .5, 1), (1 - x) / np.hypot(1 - x, 3)
        self.assertEqual(code[0, 0], 0)
        self.assertAlmostEqual(1.33 * s1, s2, places=10)


class Validity(unittest.TestCase):
    def test_independent_tracer_confirms_accepted_paths(self):
        rng = np.random.default_rng(3)
        for name in SCENES:
            for family in ("ripple", "choppy", "hammered"):
                p = problems(name, 6, 2, 21, family)
                X, ok, _, _ = run(p, cfg(solver=2, maxit=40), 12, rng)
                code, P, _, err = verify(p, X, ok)
                good = np.argwhere(code == 0)[:14]
                for i, j in good:
                    miss, why = trace(name, p["s"][p["g"][i]], p["D"][i], p["L"][i], P[i, j])
                    self.assertLess(miss, 1e-5, (name, family, why))
                for i, j in np.argwhere((code == 2) | (code == 3))[:6]:
                    self.reject(p, i, P[i, j], code[i, j])

    def reject(self, p, i, x, code):
        miss, why = trace(p["name"], p["s"][p["g"][i]], p["D"][i], p["L"][i], x)
        self.assertGreater(miss, 1e-4, (p["name"], code, why))

    def constructed(self, name, D, L, want, wave=0.):
        """Hand-built cases in which the constraint has roots that are not light paths."""
        p = problems(name, 1, 1, 0)
        p["s"][..., 1:] = 0
        if wave:  # one long crested wave
            p["s"][0, 0, [2, 3, 3 + 2 * K, 3 + 3 * K]] = 1, 2 * np.pi, .3, wave
        p["D"], p["L"] = np.array([D], float), np.array([L], float)
        X, ok, _, _ = run(p, cfg(solver=1, maxit=60), 400, np.random.default_rng(6))
        code, P, _, _ = verify(p, X, ok)
        bad = np.argwhere(code == want)
        self.assertGreater(len(bad), 0, f"{name}: no case of code {want} was produced")
        for i, j in bad[:10]:
            self.reject(p, i, P[i, j], want)
        return p, code, P

    def test_wrong_branch_roots_are_produced_and_rejected(self):
        # Mirror with the light behind it: the root is the undeflected ray through the sheet.
        self.constructed("mirror", (-.5, 0, 1), (.5, 0, -1), 2)
        # Water with both endpoints in the air: n1 sin1 = n2 sin2 holds, but the path reflects.
        self.constructed("water", (-.5, .1, 1), (.6, 0, 2), 2)

    def test_occluded_roots_are_produced_and_rejected(self):
        self.constructed("mirror", (-1.4, 0, .3), (1.4, 0, .5), 3, wave=.15)

    def test_solvers_agree_on_the_same_roots(self):
        rng = np.random.default_rng(4)
        p = problems("lens", 6, 2, 5)
        sets = []
        for s, c in ((0, 2), (1, 0), (2, 0), (0, 1)):
            X, ok, _, _ = run(p, cfg(solver=s, constraint=c, maxit=60), 400, rng)
            code, P, _, _ = verify(p, X, ok)
            sets.append([{tuple(np.round(x, 3)) for x in P[i][code[i] == 0]} for i in range(p["n"])])
        most = max(range(4), key=lambda a: sum(map(len, sets[a])))
        for other in sets:
            for a, b in zip(other, sets[most]):
                extra = [x for x in a if b and min(np.abs(np.subtract(x, y)).max() for y in b) > .01]
                self.assertLessEqual(len(extra), 1)


class Learned(unittest.TestCase):
    """The torch code used for training and the native code that is timed must be the same function."""

    def pair(self, name):
        import torch
        from model import Problem
        torch.set_num_threads(1)
        p = problems(name, 8, 2, 31)
        x = np.random.default_rng(7).uniform(-1, 1, (p["n"], 2 * p["k"]))
        t = lambda a: torch.tensor(a, dtype=torch.float64)
        return p, x, Problem(name, t(p["s"][p["g"]][:, SCENES[name]["surf"]]), t(p["D"]), t(p["L"])), t(x).reshape(-1, p["k"], 2)

    def test_torch_system_matches_native(self):
        for name in SCENES:
            p, x, q, y = self.pair(name)
            C, J = residual(p, x)
            c, Jd, Ju = q.system(y)
            np.testing.assert_allclose(c.numpy().reshape(C.shape), C, atol=1e-9)
            for v in range(p["k"]):
                np.testing.assert_allclose(Jd[:, v].numpy(), J[:, 2 * v:2 * v + 2, 2 * v:2 * v + 2], atol=1e-8)
                if v + 1 < p["k"]:
                    np.testing.assert_allclose(Ju[:, v].numpy(), J[:, 2 * v:2 * v + 2, 2 * v + 2:2 * v + 4], atol=1e-8)

    def test_network_step_matches_native(self):
        import torch
        from model import Vertex
        for ring in (False, True):
            torch.manual_seed(1)
            net = Vertex(32, ring)
            torch.nn.init.normal_(net.out.weight, 0, .3)
            net = net.double()
            for name in SCENES:
                p, x, q, y = self.pair(name)
                with torch.no_grad():
                    want = net(q, y).numpy().reshape(x.shape)
                np.testing.assert_allclose(learned(p, x, net), want, atol=2e-4)

    def test_residual_only_optimizer_matches_native_over_many_steps(self):
        import torch
        from model import Gradient
        for width in (16, 64):
            torch.manual_seed(3)
            net = Gradient(width).double()
            native, keep = net.native()
            for name in ("mirror", "lens", "pool", "slabs"):
                p, x, q, y = self.pair(name)
                m = net.start(y)
                m["s"] = m["s"].double()
                for n in range(1, 7):
                    with torch.no_grad():
                        dx, m = net(q.system(y, False), m)
                        y = (y + dx).clamp(-HALF, HALF)
                    X, _, ct, _ = run(p, cfg(solver=0, maxit=0, seed=3, net_steps=n), 1, net=native, given=x[:, None])
                    self.assertEqual(ct[2], n * p["n"])
                    np.testing.assert_allclose(X[:, 0], y.numpy().reshape(x.shape), atol=1e-4)

    def test_guard_never_accepts_a_higher_energy(self):
        import torch
        from model import Vertex
        torch.manual_seed(2)
        net = Vertex(32, False)
        torch.nn.init.normal_(net.out.weight, 0, 3.)  # deliberately bad proposals
        native, keep = net.native()
        for name in ("glints", "slabs"):
            p, x, _, _ = self.pair(name)
            before = (residual(p, x)[0] ** 2).sum(1)
            X, _, _, _ = run(p, cfg(solver=0, maxit=0, seed=3, net_steps=1), 1, net=native, given=x[:, None])
            after = (residual(p, X[:, 0])[0] ** 2).sum(1)
            self.assertTrue((after <= before + 1e-15).all())
            self.assertTrue((after == before).any(), "no proposal was rejected")


if __name__ == "__main__":
    unittest.main()

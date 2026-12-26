import struct
import unittest

import numpy as np

import nedo
import photons as ph
from photons import FLOOR, Classic, Learned, base, energy, known, mass_errors, project, solve, water
from run import energy_rules, image_rules, known_rules, MARKS, wins


def shader(features, rows):
    """Second implementation with the shader's own index arithmetic, in double precision. Shares no code with nedo.py."""
    raw = nedo.CHECKPOINT.read_bytes()[32:]
    f32 = lambda word: struct.unpack_from("<f", raw, 4 * word)[0]
    pair = lambda word: struct.unpack_from("<ee", raw, 4 * word)
    store = lambda v: [struct.unpack("<e", struct.pack("<e", x))[0] for x in v]
    silu = lambda x: x / (1 + np.exp(-x))
    gelu = lambda x: .5 * x * (1 + np.tanh(.7978845608 * (x + .044715 * x**3)))

    def dense(at, bias, out, x):
        x, y = list(x) + [0.] * (len(x) % 2), [f32(bias + c) for c in range(out)]
        for k in range(len(x) // 2):
            for c in range(out):
                lo, hi = pair(at + k * out + c)
                y[c] += lo * x[2 * k] + hi * x[2 * k + 1]
        return np.array(y)

    def norm(x):
        return (x - x.mean()) / np.sqrt(x.var() + 1e-5)

    def head(at, bias, x):
        return np.array([sum(x[c] * f32(at + 96 * a + c) for c in range(96)) + f32(bias + a) for a in range(3)])

    h = [dense(576, 5184, 96, silu(dense(0, 480, 96, f))) for f in features]
    v, out = [np.array(store(norm(x))) for x in h], []
    for i, row in enumerate(rows):
        r = np.array(store(h[i])) + dense(5280, 9888, 96, np.mean([v[j] for j in row], 0))
        out.append(norm(r + dense(28800, 47232, 96, gelu(dense(9984, 28416, 384, norm(r))))))
    direction = [np.tanh(head(52032, 52320, silu(dense(47328, 51936, 96, x)))) for x in out]
    return np.array(direction), 2 * np.tanh(head(57028, 57316, silu(dense(52324, 56932, 96, np.mean(out, 0)))) / 2) - 1


class Network(unittest.TestCase):
    def test_port_matches_shader_indexing(self):
        x = np.random.default_rng(0).normal(0, 2, (5, 9))
        rows = [[0, 1, 2], [1, 0], [2, 0, 3, 4], [3, 2], [4, 2]]
        ptr = np.r_[0, np.cumsum([len(r) for r in rows])]
        d, c = nedo.Nedo()(x, np.concatenate(rows), ptr)
        want_d, want_c = shader(x, rows)
        np.testing.assert_allclose(d, want_d, atol=2e-3)
        np.testing.assert_allclose(c, want_c, atol=2e-3)

    def test_scrambling_keeps_the_values(self):
        a, b = nedo.Nedo(), nedo.Nedo(0)
        for k in a.w:
            self.assertFalse(np.array_equal(a.w[k], b.w[k]))
            np.testing.assert_array_equal(np.sort(a.w[k].ravel()), np.sort(b.w[k].ravel()))


class Photons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.net = water("waves", 1000, 3000), nedo.Nedo()

    def test_gradient_and_balance_of_forces(self):
        p = water("waves", 1000, 1500)
        p.pinned[:] = False
        shift = np.random.default_rng(1).normal(0, 1e-4, p.home.shape)
        _, g = energy(p, shift)
        self.assertLess(np.abs(g.sum(0)).max(), 1e-9 * np.abs(g).sum())
        way = np.random.default_rng(2).normal(size=g.shape) * p.radius[:, None]
        h = 1e-6
        slope = (energy(p, shift + h * way)[0] - energy(p, shift - h * way)[0]) / (2 * h)
        self.assertAlmostEqual(slope / (g * way).sum(), 1, places=3)

    def test_neighbours_share_a_sheet(self):
        p = self.p
        self.assertGreater(len(np.unique(p.sheet)), 1)
        self.assertTrue((p.sheet[p.a] == p.sheet[p.b]).all())
        self.assertTrue((np.diff(p.ptr) >= 1).all())

    def test_classic_step_is_the_baseline_formula(self):
        p = known("uniform", True, 400)
        p.radius[:] = p.reach[:] = p.radius.max()
        s = Classic(.7)
        s.start(p)
        got = s(energy(p, np.zeros_like(p.home))[1])
        for i in np.flatnonzero(~p.pinned)[:40]:
            near = [j for j in p.nbr[p.ptr[i]:p.ptr[i + 1]] if j != i]
            d = p.home[i] - p.home[near]
            r = p.radius[0] / np.linalg.norm(d, axis=1) - 1
            np.testing.assert_allclose(got[i], .7 * (d * np.maximum(r, 0)[:, None]).mean(0), rtol=1e-6, atol=1e-12)

    def test_no_force_no_motion(self):
        s = Learned(self.net, .0125)
        s.start(self.p)
        self.assertEqual(np.abs(s(np.zeros_like(self.p.home))).max(), 0)

    def test_pins_limit_and_history(self):
        s = Learned(self.net, .0125)
        shift = solve(self.p, s, (4,))[4][0]
        self.assertGreater(np.abs(shift).max(), 0)
        self.assertEqual(np.abs(shift[self.p.pinned]).max(), 0)
        inside = (np.abs(self.p.home - .5) < .35).all(1)
        move = np.abs(np.einsum("nji,nj->ni", self.p.U, shift))
        self.assertTrue((move <= self.p.spacing * self.p.S + 1e-12)[inside].all())
        np.testing.assert_array_equal(shift, solve(self.p, s, (4,))[4][0])  # nothing survives from the previous solve

    def test_scene_units_do_not_matter(self):
        p, c = known("uniform", True, 600), .25
        q = ph.Problem(p.home * c, p.J, p.sheet, p.spacing * c, p.pinned, hi=(c, c))
        for s in (lambda: Classic(.5), lambda: Learned(self.net, .0125)):
            a, b = solve(p, s(), (3,))[3], solve(q, s(), (3,))[3]
            np.testing.assert_allclose(b[0], a[0] * c, atol=2e-3 * np.abs(a[0]).max() * c)

    def test_half_turn(self):
        p = known("uniform", True, 600)
        a, b = Learned(self.net, .0125), Learned(self.net, .0125, basis=-FLOOR)
        x, y = solve(p, a, (3,))[3][0], solve(p, b, (3,))[3][0]
        np.testing.assert_allclose(x, y, atol=1e-3 * np.abs(x).max())

    def test_splat_bridge_matches_the_baseline(self):
        p = water("waves", 1000)
        q = base.Sequence(p.scene, base.config(n=ph.N, splat=2, scale=1.))
        q.index = ph.FRAME
        img, _, pts = q.step(points=True)
        np.testing.assert_allclose(pts[p.ids, :2], p.home, atol=1e-9)
        np.testing.assert_allclose(ph.image(p, np.zeros_like(p.home), dict(splat=2, scale=1.)), img, atol=1e-7)
        moved = project(p, np.full_like(p.home, .003), 1.)
        self.assertGreater(np.abs(ph.image(p, moved, dict(splat=2, scale=1.)) - img).max(), 1e-3)  # also checks total flux


class KnownAnswers(unittest.TestCase):
    def test_half_the_light_is_left_of_a_quarter(self):
        for name, want in (("uniform", .25), ("square", .5), ("fold", .5)):
            for random in (False, True):
                p = known(name, random, 20000)
                self.assertAlmostEqual((p.home[:, 0] < .25).mean(), want, delta=.015)
                self.assertLess(mass_errors(name, p.home, p.home)["bins"], .2)

    def test_spreading_is_seen_as_drift(self):
        p = known("square", False)
        flat = np.c_[np.sqrt(p.home[:, 0]), p.home[:, 1]]  # fully evened out: wrong for this light
        m = mass_errors("square", flat, p.home)
        self.assertAlmostEqual(m["drift"]["0.25"], -.25, delta=.01)
        self.assertGreater(m["bins"], 2 * m["bins_still"])


class Rules(unittest.TestCase):
    def test_wins_needs_margin_and_every_scene(self):
        self.assertTrue(wins([-.1, -.1], [0, 0]))
        self.assertFalse(wins([-.03, -.03], [0, 0]))
        self.assertFalse(wins([-.5, .01], [0, 0]))

    def test_classic_may_use_all_its_iterations(self):
        flat = lambda v: {t: [v, v] for t in MARKS}
        e = dict(nedo=flat(-1.), classic=flat(-.5), scrambled=flat(0.), step_only=flat(0.))
        self.assertTrue(energy_rules(e, 1)["useful"])
        e["classic"][30] = [-2., -2.]
        r = energy_rules(e, 1)
        self.assertTrue(r["equal_steps"])
        self.assertFalse(r["useful"])

    def test_side_effects_block_success(self):
        row = dict(smape=.2, nrmse=.4, flux=.05, peak_abs=.5, peak_signed=.1, sharpness=.8)
        case = lambda **kw: image_rules(dict(still=[row] * 4, classic=[row] * 4, nedo=[row | dict(smape=.1) | kw] * 4))
        self.assertTrue(all(case().values()))
        for kw in (dict(smape=.2), dict(flux=.06), dict(peak_abs=.7), dict(peak_signed=-.2), dict(sharpness=.7)):
            self.assertFalse(all(case(**kw).values()), kw)
        good = dict(arm="nedo", cap=1., drift={"0.25": 0.}, leaked=0., bins=.1, bins_still=.2)
        self.assertTrue(known_rules([good]))
        for kw in (dict(drift={"0.25": -.01}), dict(leaked=.01), dict(bins=.3)):
            self.assertFalse(known_rules([good | kw]))
        self.assertFalse(known_rules([]))


if __name__ == "__main__":
    unittest.main()

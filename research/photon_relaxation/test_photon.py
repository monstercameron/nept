import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CONFIRM, CROP, ETA, GATE, MARGIN, P, TUNE, Folds, Sequence, config, errors, landings, lib,
                    make_scene, ptr, reference, temporal)
from experiment import MEASURED, SETTINGS, compare, gate

KINDS = ("waves", "cross", "fast", "step", "rough", "deep")
W = 1 + 2 * MARGIN
ARMS = [dict(splat=0), dict(splat=1), dict(splat=2)] + \
       [dict(splat=s, guard=g, iters=6, rebuild=2) for g, s in ((0, 1), (1, 1), (2, 2), (2, 1))]


def trace(s, t, uv):
    """Independent tracer: vector form of Snell's law and explicit planes. Shares no formula with photon.cpp."""
    k = np.c_[np.array(s.kx), np.array(s.ky)]
    arg = uv @ k.T - np.array(s.om) * t + np.array(s.ph)
    a = np.array(s.a)
    h, g = np.cos(arg) @ a, -(np.sin(arg) * a) @ k
    N = np.c_[-g, np.ones(len(g))]
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    I = np.array([0., 0., -1.])
    c = -(N @ I)
    T = ETA * I + (ETA * c - np.sqrt(1 - ETA**2 * (1 - c**2)))[:, None] * N
    at = lambda depth: uv + T[:, :2] * ((h + depth) / -T[:, 2])[:, None]
    high, low = at(s.depth2), at(s.depth)
    up = high[:, 0] > s.edge
    return np.where(up[:, None], high, low), np.where(up, 1, np.where(low[:, 0] > s.edge, -1, 0))


class Physics(unittest.TestCase):
    def test_landings_match_independent_tracer(self):
        uv = np.random.default_rng(0).uniform(-MARGIN, 1 + MARGIN, (4000, 2))
        for kind in KINDS:
            s = make_scene(kind, 3)
            out, (x, patch) = landings(s, 2.5, uv), trace(s, 2.5, uv)
            np.testing.assert_array_equal(out[:, 2], patch)
            np.testing.assert_allclose(out[:, :2], x, atol=1e-10)
        self.assertEqual(set(trace(make_scene("step", 3), 2.5, uv)[1]), {-1, 0, 1})

    def test_derivatives_match_finite_differences(self):
        uv, e = np.random.default_rng(1).uniform(0, 1, (2000, 2)), 1e-6
        for kind in ("waves", "deep", "step"):
            s = make_scene(kind, 4)
            mid = landings(s, 1, uv)
            for b in (0, 1):
                d = np.eye(2)[b] * e
                (up, pu), (dn, pd) = trace(s, 1, uv + d), trace(s, 1, uv - d)
                same = (pu == mid[:, 2]) & (pd == mid[:, 2]) & (pu >= 0)
                np.testing.assert_allclose(mid[same][:, [3 + b, 5 + b]], ((up - dn) / (2 * e))[same], atol=1e-5)

    def test_emission_margin_is_wide_enough(self):
        uv = np.random.default_rng(2).uniform(-MARGIN, 1 + MARGIN, (20000, 2))
        for kind, seed in [(k, s) for k in KINDS for s in range(8)]:  # deliberately not the scored seeds
            shift = landings(make_scene(kind, seed), 0, uv)[:, :2] - uv
            self.assertLess(np.abs(shift).max(), MARGIN)

    def test_reference_matches_one_dimensional_fold(self):
        s = make_scene("fold", 5)
        u = (np.arange(4_000_000) + .5) / 4_000_000 * W - MARGIN
        x = np.concatenate([trace(s, 0, np.c_[p, np.zeros(len(p))])[0][:, 0] for p in np.array_split(u, 20)])
        want = np.histogram(x, P, (0, 1))[0] * W * P / len(u)
        got = reference(s, 0)[P // 2 - 20:P // 2 + 20].mean(0)
        self.assertGreater(want.max(), 3)  # there really is a fold
        np.testing.assert_allclose(got, want, rtol=.03, atol=.03)


class Photons(unittest.TestCase):
    def test_neighbours_match_brute_force(self):
        rng = np.random.default_rng(0)
        xy = np.r_[rng.uniform(0, 1, (300, 2)), np.clip(rng.normal(.5, .01, (300, 2)), 0, 1)]
        patch = (xy[:, 0] > .5).astype(np.int32)
        K, ids, d2 = 12, np.empty((600, 12), np.int32), np.empty((600, 12))
        xy = np.ascontiguousarray(xy)
        lib().neighbours(600, ptr(xy), ptr(patch), K, ptr(ids), ptr(d2))
        D = ((xy[:, None] - xy[None])**2).sum(-1)
        D[patch[:, None] != patch[None]] = np.inf
        np.fill_diagonal(D, np.inf)
        np.testing.assert_allclose(d2, np.sort(D, 1)[:, :K], atol=1e-14)
        self.assertTrue((patch[ids] == patch[:, None]).all())

    def test_flux_is_kept_on_every_surface(self):
        for kw in ARMS:
            for kind in ("waves", "step"):
                q = Sequence(make_scene(kind, 1), config(n=6000, **kw))
                img, st, pts = q.step(points=True)
                on = pts[pts[:, 4] >= 0]
                self.assertEqual(len(on), st.landed)
                self.assertEqual(st.outside, 0)
                each = W * W / 6000 * P * P
                if kind == "step":
                    for half, part in ((0, img[:, :P // 2]), (1, img[:, P // 2:])):
                        self.assertAlmostEqual(part.sum() / (each * (on[:, 4] == half).sum()), 1, places=9)
                self.assertAlmostEqual(img.sum() / (each * len(on)), 1, places=9)

    def test_relaxation_evens_out_uniform_light(self):
        s = make_scene("waves", 1, focus=1e-6)
        image = {}
        for g in (0, 1, 2):
            for it in (0, 16):
                q = Sequence(s, config(n=20000, emission=1, guard=g, iters=it, splat=1, cap=2.))
                image[g, it] = errors(q.step()[0], np.ones((P, P)))["nrmse"]
            self.assertLess(image[g, 16], .8 * image[g, 0])

    def test_footprint_cap_holds(self):
        s, cap = make_scene("deep", 1), .5
        q = Sequence(s, config(n=8000, guard=2, iters=8, cap=cap, splat=2, neighbours=12))
        _, st, pts = q.step(points=True)
        self.assertGreater(st.moved, 0)
        i = np.arange(8000)
        shifted = [(np.modf((i + 1) * g + self.offset(b))[0]) * W - MARGIN for b, g in ((1, .7548776662466927), (2, .5698402909980532))]
        land = landings(s, 0, np.c_[shifted[0], shifted[1]])
        on = pts[:, 4] >= 0
        np.testing.assert_allclose(land[on, :2], pts[on, 2:4], atol=1e-9)
        U, S, _ = np.linalg.svd(land[on, 3:].reshape(-1, 2, 2))
        move = np.einsum("nij,ni->nj", U, pts[on, :2] - pts[on, 2:4])
        inside = (np.abs(pts[on, 2:4] - .5) < .35).all(1)  # reflection at the border may change the direction
        self.assertTrue((np.abs(move) <= cap * S * W / np.sqrt(8000) + 1e-9)[inside].all())

    @staticmethod
    def offset(b, seed=7):
        """Same hash as photon.cpp."""
        M = 2**64 - 1
        x = (seed * 2 + b + 0x9E3779B97F4A7C15) & M
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M
        return ((x ^ (x >> 31)) >> 11) * 2.**-53

    def test_only_warm_arms_remember_the_last_frame(self):
        s = make_scene("waves", 1)
        for keep in (0., .8):
            c = config(n=5000, guard=1, iters=2, splat=1, keep=keep)
            a, b = Sequence(s, c), Sequence(s, c)
            a.step()
            b.index = 1
            (ia, sa), (ib, _) = a.step(), b.step()
            self.assertEqual(sa.carried > 0, keep > 0)
            self.assertEqual(np.array_equal(ia, ib), keep == 0)


class Metrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = reference(make_scene("waves", 6), 0)
        cls.folds = Folds(cls.ref)

    def test_perfect_image(self):
        self.assertGreater(len(self.folds.y), 50)
        m = self.folds.measure(self.ref) | errors(self.ref, self.ref)
        self.assertAlmostEqual(m.pop("sharpness"), 1)
        self.assertTrue(all(abs(v) < 1e-12 for v in m.values()), m)
        self.assertEqual(temporal(self.ref, self.ref, self.ref, self.ref), 0)

    def test_blur_lowers_sharpness(self):
        blurred = sum(np.roll(self.ref, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9
        self.assertLess(self.folds.measure(blurred)["sharpness"], .8)

    def test_signed_offset_sees_shift_towards_bright_side(self):
        y, x = np.mgrid[0:P, 0:P] + .5
        d = x - 80.2
        ref = .3 + 5 * np.exp(-np.maximum(d, 0) / 6) * (d > 0) + 2 * np.exp(-(d / 1.2)**2)
        for move in (1, -1):
            m = Folds(ref).measure(np.roll(ref, move, 1))
            self.assertAlmostEqual(m["peak_signed"], move, delta=.3)

    def test_blocks_see_misplaced_flux_that_the_total_hides(self):
        moved = np.roll(self.ref[CROP:-CROP, CROP:-CROP], 8, 1)
        img = self.ref.copy()
        img[CROP:-CROP, CROP:-CROP] = moved
        e = errors(img, self.ref)
        self.assertLess(abs(e["total"]), 1e-12)
        self.assertGreater(e["flux"], .05)


def rows(arm, **change):
    base = dict(smape=.2, nrmse=.4, flux=.05, temporal=.3, ms=4., peak_abs=.5, peak_signed=.1, sharpness=.8, outside=0,
                signed_by_frame=[.1] * 8)
    return [dict(base, arm=arm, kind=k, seed=s) | change for k, s in GATE]


class Rules(unittest.TestCase):
    def verdict(self, **change):
        good = dict(smape=.15, nrmse=.3)
        return compare(rows("knn") + rows("warm_pca", **(good | change)), "warm_pca", "knn")

    def test_seed_sets_are_disjoint(self):
        sets = [{s for _, s in x} for x in (TUNE, GATE, CONFIRM)]
        self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))

    def test_a_clear_improvement_passes(self):
        self.assertTrue(self.verdict()["passed"])

    def test_any_side_effect_blocks_success(self):
        for change in (dict(nrmse=.4), dict(temporal=.33), dict(peak_signed=-.3), dict(signed_by_frame=list(np.linspace(.1, .4, 8))),
                       dict(flux=.06), dict(sharpness=.7), dict(peak_abs=.7), dict(ms=5.), dict(outside=1)):
            self.assertFalse(self.verdict(**change)["passed"], change)

    def test_cost_model_alone_cannot_open_the_gate(self):
        r = {s: dict(ideal_step=dict(passed=s not in MEASURED)) for s in SETTINGS}
        self.assertEqual(gate(r), dict(gate_open=False, passes_only_in_cost_model=True))
        r[MEASURED[0]]["ideal_step"]["passed"] = True
        self.assertTrue(gate(r)["gate_open"])


if __name__ == "__main__":
    unittest.main()

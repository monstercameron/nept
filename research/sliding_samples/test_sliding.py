"""Checks of the sliding methods. Run: python -m unittest test_sliding"""
import unittest
from dataclasses import replace

import numpy as np

import bench
import sliding
from sliding import DEFAULTS, Settings, Sliding, Springs


def random_springs(n=12, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(1, 16, (n, n - 1)), rng.uniform(1, 16, (n - 1, n))


class SpringTests(unittest.TestCase):
    def test_force_is_the_downhill_slope_of_energy(self):
        rng = np.random.default_rng(2)
        wh, wv = random_springs(6)
        x = bench.lattice(6) + rng.normal(0, .02, (6, 6, 2))
        force = sliding.spring_force(x, wh, wv)
        for i, j, c in ((2, 3, 0), (4, 1, 1), (0, 2, 0), (3, 5, 1)):
            step = np.zeros_like(x)
            step[i, j, c] = 1e-5
            slope = (sliding.spring_energy(x + step, wh, wv)
                     - sliding.spring_energy(x - step, wh, wv)) / 2e-5
            self.assertAlmostEqual(-slope, force[i, j, c], places=6)
        self.assertTrue((force[:, (0, -1), 0] == 0).all() and (force[(0, -1), :, 1] == 0).all())

    def test_matrix_matches_force_and_is_symmetric(self):
        rng = np.random.default_rng(3)
        wh, wv = random_springs()
        springs = Springs.finest(wh, wv)
        x = bench.lattice(12)
        move = rng.normal(size=(2, 12, 12)) * springs.free
        after = sliding.spring_force(x + np.moveaxis(move, 0, 2), wh, wv)
        change = np.moveaxis(sliding.spring_force(x, wh, wv) - after, 2, 0)
        np.testing.assert_allclose(springs.apply(move), change, atol=1e-10)
        cycle = sliding.Multiscale(springs)
        a, b = rng.normal(size=(2, 2, 12, 12)) * springs.free
        self.assertAlmostEqual(float((a * cycle(b)).sum()), float((b * cycle(a)).sum()), places=9)
        self.assertGreater(float((a * cycle(a)).sum()), 0)

    def test_coarse_level_is_the_grouped_matrix(self):
        wh, wv = random_springs()
        fine = Springs.finest(wh, wv)
        coarse = fine.coarser()
        d = np.random.default_rng(4).normal(size=(2, 6, 6))
        spread = d.repeat(2, 1).repeat(2, 2) * fine.free
        want = fine.apply(spread).reshape(2, 6, 2, 6, 2).sum((2, 4))
        np.testing.assert_allclose(coarse.apply(d), want, atol=1e-10)

    def test_multiscale_gets_closer_than_plain_in_five_steps(self):
        centers = bench.pixel_centers(sliding.MONITOR)
        near = np.exp(-((centers - .4) ** 2).sum(1) / .01).reshape(sliding.MONITOR, -1)
        monitor = 1 + 3 * near
        x, tri = bench.lattice(), bench.lattice_triangles()

        # Neither force nor energy falls steadily here: stiffness changes as points
        # move. Compare the distance to the solved net instead.
        solved, _ = sliding.relax(x, tri, monitor, Settings(1500, momentum=.9))
        force = sliding.spring_force(solved, *sliding.spring_weights(monitor, solved))
        self.assertLess(np.abs(force).max(), 1e-8)

        def distance(solver):
            y, _ = sliding.relax(x, tri, monitor, Settings(5, solver))
            return np.sqrt(((y - solved) ** 2).sum(2).mean())

        self.assertLess(distance("multiscale"), .3 * distance("plain"))


class GuardTests(unittest.TestCase):
    def test_wild_moves_never_break_the_mesh(self):
        tri = bench.lattice_triangles()
        rng = np.random.default_rng(5)
        x = bench.lattice()
        for size in (.2, 2, 20, 200):
            for _ in range(5):
                move = rng.normal(0, size * bench.CELL, x.shape)
                move[:, (0, -1), 0] = 0
                move[(0, -1), :, 1] = 0
                x, _ = sliding.guard(x, move, tri)
                bench.check_mesh(x.reshape(-1, 2), tri)
                width, edge = sliding.triangle_limits(x.reshape(-1, 2), tri)
                self.assertGreaterEqual(width.min(), sliding.MIN_WIDTH)
                self.assertLessEqual(edge.max(), sliding.MAX_EDGE)

    def test_a_collapsed_triangle_is_rejected(self):
        x, tri = bench.lattice(), bench.lattice_triangles()
        move = np.zeros_like(x)
        for i, j in ((5, 5), (5, 6), (6, 6)):      # one triangle onto its first corner
            move[i, j] = x[5, 5] - x[i, j]
        y, _ = sliding.guard(x, move, tri)
        bench.check_mesh(y.reshape(-1, 2), tri)
        self.assertGreaterEqual(sliding.triangle_limits(y.reshape(-1, 2), tri)[0].min(),
                                sliding.MIN_WIDTH)

    def test_bad_numbers_are_ignored_and_safe_moves_kept(self):
        x, tri = bench.lattice(), bench.lattice_triangles()
        move = np.zeros_like(x)
        move[5, 5] = np.nan
        np.testing.assert_array_equal(sliding.guard(x, move, tri)[0], x)
        move[5, 5] = .1 * bench.CELL
        y, scale = sliding.guard(x, move, tri)
        np.testing.assert_allclose(y, x + move)
        self.assertTrue((scale == 1).all())


class MonitorTests(unittest.TestCase):
    def blob(self, center):
        d = ((bench.pixel_centers(sliding.MONITOR) - center) ** 2).sum(1)
        return np.exp(-d / .004).reshape(sliding.MONITOR, -1)

    def test_shift_direction_and_size(self):
        n = sliding.MONITOR
        shift = sliding.shift_between(self.blob((.4, .5)), self.blob((.4 + 2.3 / n, .5 - 1.4 / n)))
        np.testing.assert_allclose(shift, (2.3, -1.4), atol=.1)

    def test_no_shift_without_a_match(self):
        zero = np.zeros((sliding.MONITOR, sliding.MONITOR))
        np.testing.assert_array_equal(sliding.shift_between(self.blob((.4, .5)), zero), 0)
        np.testing.assert_array_equal(
            sliding.shift_between(self.blob((.2, .2)), self.blob((.8, .8))), 0)

    def test_grid_lookup_is_linear(self):
        n = sliding.MONITOR
        centers = bench.pixel_centers(n)
        grid = (centers[:, 0] - 2 * centers[:, 1]).reshape(n, n)
        points = np.random.default_rng(6).uniform(.05, .95, (100, 2))
        np.testing.assert_allclose(sliding.sample_grid(grid, points),
                                   points[:, 0] - 2 * points[:, 1], atol=1e-9)


class RunTests(unittest.TestCase):
    def test_queries_and_valid_meshes_through_a_vanishing_shadow(self):
        # run_method checks every mesh and value; here we check the count.
        scene = bench.make_scene("dev", 2 * bench.SEEN_MOTIONS.index("vanish"))
        for name in ("slide_plain_5", "slide_multi_5", "slide_predict_5"):
            result = bench.run_method(Sliding(name, DEFAULTS[name]), scene, res=64, lags=False)
            self.assertEqual(result["summary"]["max_queries"], bench.BUDGET)
            self.assertEqual(result["summary"]["total_queries"], bench.BUDGET * bench.FRAMES)
            self.assertEqual(result["summary"]["oracle_points"], 0)

    def test_placement_uses_only_the_past(self):
        # Change the light from frame 20 on: placement at frame 20 must not react.
        scene = bench.make_scene("dev", 2)
        other = replace(scene, opacity=scene.opacity.copy())
        other.opacity[20 + bench.PAD:] = 0
        meshes = []
        for s in (scene, other):
            seen = {}
            bench.run_method(Sliding("p", DEFAULTS["slide_predict_5"]), s, res=32, lags=False,
                             watch=lambda frame, out: seen.__setitem__(frame, out.xy))
            meshes.append(seen)
        np.testing.assert_array_equal(meshes[0][20], meshes[1][20])
        self.assertFalse(np.array_equal(meshes[0][21], meshes[1][21]))

    def test_current_light_needs_the_privileged_mark(self):
        method = Sliding("current", replace(DEFAULTS["slide_multi_5"], current=True))
        self.assertTrue(method.privileged)
        scene = bench.make_scene("dev", 2)
        self.assertTrue(bench.run_method(method, scene, res=32, lags=False)["privileged"])
        method.privileged = False
        with self.assertRaises(PermissionError):
            bench.run_method(method, scene, res=32, lags=False)


if __name__ == "__main__":
    unittest.main()

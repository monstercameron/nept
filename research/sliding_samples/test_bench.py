"""Checks of the shared benchmark. Run: python -m unittest test_bench"""
import unittest

import numpy as np

import bench
from sliding import Fixed


class Shapes(unittest.TestCase):
    def test_distance_to_a_box(self):
        box = [np.array([(-1., -2.), (1., -2.), (1., 2.), (-1., 2.)])]
        points = np.array([(0, 0), (.9, 0), (3, 0), (4, 6), (0, -2.5)], float)
        np.testing.assert_allclose(bench.polygon_distance(points, box), [-1, -.1, 2, 5, .5])

    def test_winding_does_not_matter(self):
        points = np.random.default_rng(0).uniform(-.7, .7, (500, 2))
        for polygons in bench.SHAPES.values():
            a = bench.polygon_distance(points, polygons)
            b = bench.polygon_distance(points, [p[::-1] for p in polygons])
            np.testing.assert_allclose(a, b)
            self.assertTrue((a < 0).any() and (a > 0).any())


class Scenes(unittest.TestCase):
    def test_splits_are_repeatable_and_balanced(self):
        for split, (_, shapes, motions) in bench.SPLITS.items():
            scenes = [bench.make_scene(split, i) for i in range(bench.scene_count(split))]
            self.assertEqual({s.motion for s in scenes}, set(motions))
            self.assertEqual(sum(s.soft for s in scenes), len(motions))
            self.assertTrue({s.shape for s in scenes} <= set(shapes))
            again = bench.make_scene(split, 3)
            np.testing.assert_array_equal(again.center, scenes[3].center)
        self.assertFalse(np.array_equal(bench.make_scene("dev", 2).center,
                                        bench.make_scene("test_seen", 2).center))

    def test_events(self):
        def pick(motion):
            return bench.make_scene("dev", 2 * bench.SEEN_MOTIONS.index(motion))

        event = bench.EVENT
        s = pick("vanish")
        self.assertTrue(np.isfinite(s.evaluate(event - 1, [(.5, .5)])[1]).all())
        self.assertTrue(np.isinf(s.evaluate(event, [(.5, .5)])[1]).all())
        s = pick("stop")
        at = event + bench.PAD
        self.assertGreater(np.abs(s.center[at] - s.center[at - 1]).sum(), 0)
        np.testing.assert_array_equal(s.center[at + 1], s.center[at])
        s = pick("reverse")
        np.testing.assert_allclose(s.center[at + 3], s.center[at - 3])

    def test_soft_edges_are_blurred_and_hard_edges_are_not(self):
        points = bench.pixel_centers(200)
        for soft in (0, 1):
            scene = bench.make_scene("dev", 2 + soft)
            light, distance = scene.evaluate(20, points)
            falloff = 1 + ((points - scene.lamp[20 + bench.PAD]) ** 2).sum(1) / scene.lamp_height ** 2
            shade = light * falloff ** 2
            between = (shade > bench.AMBIENT + 1e-6) & (shade < 1 - 1e-6)
            self.assertEqual(bool(between.any()), bool(soft))


class Meter(unittest.TestCase):
    def test_every_point_costs_one(self):
        meter = bench.LightMeter(bench.make_scene("dev", 2))
        meter.begin(0)
        point = np.full((1000, 2), .5)
        meter.query(point, "pilot")
        meter.query(point)
        self.assertEqual((meter.used, meter.tags), (2000, {"pilot": 1000, "vertex": 1000}))
        with self.assertRaises(bench.BudgetExceeded):
            meter.query(point)
        self.assertEqual(meter.used, 2000)
        meter.begin(1)
        meter.query(point)
        self.assertEqual((meter.used, meter.total, meter.calls), (1000, 3000, 1))

    def test_oracle_is_closed_to_causal_methods(self):
        scene = bench.make_scene("dev", 2)
        meter = bench.LightMeter(scene)
        meter.begin(0)
        with self.assertRaises(PermissionError):
            meter.oracle(8)
        self.assertFalse(any(v is scene for k, v in vars(meter).items() if not k.startswith("_")))


class Meshes(unittest.TestCase):
    def setUp(self):
        self.xy = bench.lattice(7).reshape(-1, 2)
        self.tri = bench.lattice_triangles(7)

    def test_accepts_lattices_and_rejects_faults(self):
        bench.check_mesh(self.xy, self.tri)
        flipped = self.xy.copy()
        flipped[3 * 7 + 3] = (.9, .9)
        with self.assertRaises(ValueError):
            bench.check_mesh(flipped, self.tri)
        with self.assertRaises(ValueError):
            bench.check_mesh(self.xy, self.tri[1:])
        with self.assertRaises(ValueError):
            bench.check_mesh(self.xy, np.concatenate((self.tri, self.tri[:1])))

    def test_rejects_a_t_junction(self):
        # The centre splits only the lower triangle's diagonal.
        xy = np.array([(0, 0), (1, 0), (1, 1), (0, 1), (.5, .5)], float)
        with self.assertRaises(ValueError):
            bench.check_mesh(xy, np.array([(0, 1, 4), (1, 2, 4), (0, 2, 3)]))
        bench.check_mesh(xy, np.array([(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]))

    def test_raster_reproduces_a_plane_on_an_uneven_mesh(self):
        rng = np.random.default_rng(1)
        x = bench.lattice(7)
        x[1:-1, 1:-1] += rng.uniform(-.04, .04, (5, 5, 2))
        xy = x.reshape(-1, 2)
        bench.check_mesh(xy, self.tri)
        points = bench.pixel_centers(90)
        want = .3 + .5 * points[:, 0] - .2 * points[:, 1]
        for chunk in (4_000_000, 97):
            index, weights = bench.rasterize(xy, self.tri, 90, chunk)
            self.assertTrue((index >= 0).all())
            got = bench.interpolate(index, weights, self.tri, .3 + .5 * xy[:, 0] - .2 * xy[:, 1])
            np.testing.assert_allclose(got, want, atol=1e-12)


class Scoring(unittest.TestCase):
    def test_fixed_run(self):
        result = bench.run_method(Fixed(), bench.make_scene("dev", 2), res=64)
        s = result["summary"]
        self.assertEqual(s["max_queries"], bench.BUDGET)
        self.assertEqual((s["query_calls"], s["batches"]), (1, None))
        self.assertEqual(s["total_queries"], bench.BUDGET * bench.FRAMES)
        self.assertTrue(0 < s["rel_l1"] < .1)
        self.assertGreater(s["edge_l1"], s["rel_l1"])

    def test_false_freshness_is_caught(self):
        class Stale(Fixed):
            def step(self, frame, meter):
                out = super().step(frame, meter)
                if frame == 0:
                    self.first = out.values
                return bench.Frame(out.xy, out.tri, self.first, out.age)

        with self.assertRaises(ValueError):
            bench.run_method(Stale(), bench.make_scene("dev", 2), res=32, lags=False)

    def test_a_delayed_image_shows_its_lag(self):
        scene = bench.make_scene("dev", 2)      # steady, hard
        refs = bench.References(scene, 128)
        xy, tri = bench.lattice(96).reshape(-1, 2), bench.lattice_triangles(96)
        out = bench.Frame(xy, tri, scene.light(20 - 4, xy), np.zeros(len(xy), int))
        self.assertEqual(bench.score_frame(refs, 20, out)[0]["image_lag"], 4)

    def test_paired_ratio(self):
        rows = [{"scene": i, "method": m, "summary": {"rel_l1": v * (i + 1)}}
                for i in range(6) for m, v in (("a", 1.), ("b", 2.))]
        ratio = bench.paired_ratio(rows, "a", "b", draws=100)
        self.assertAlmostEqual(ratio["ratio"], .5)
        self.assertAlmostEqual(ratio["high"], .5)
        self.assertEqual(ratio["wins"], 6)


if __name__ == "__main__":
    unittest.main()

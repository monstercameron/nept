"""Checks for the adaptive controls. Not yet run.

Put research/sliding_samples (bench.py) on PYTHONPATH, then:

    python -B -m unittest -v test_adaptive

The lights here are toys for finding bugs. They are not benchmark scenes and say nothing about accuracy.
"""
import unittest
import numpy as np

import bench
from adaptive import DEFAULTS, Adaptive, Edges, Mesh, Settings, grid, motion, variants
from sliding import Fixed


def methods():
    return variants(DEFAULTS)


class Toy:
    """Stands in for a bench scene. `light` is a function of (frame, x, y)."""

    def __init__(self, light):
        self.function, self.asked = light, []

    def light(self, frame, xy):
        self.asked.append(frame)
        return np.broadcast_to(np.asarray(self.function(frame, xy[:, 0], xy[:, 1]), float), len(xy)).copy()


def disc(speed=.01, radius=.2):
    return lambda t, x, y: np.where((x-.35-speed*t)**2+(y-.5)**2 < radius**2, .1, 1.)


def bar(t, x, y):
    """Narrower than a pilot cell. It covers the pilots at x = .5 first and has slipped between them by frame 2."""
    return np.where(np.abs(x-.5-.01*t) < .014, .1, 1.)


def play(method, light, frames=4, budget=bench.BUDGET):
    scene = Toy(light)
    meter = bench.LightMeter(scene, budget, method.privileged)
    method.reset(bench.RunInfo(frames, budget, bench.CELL))
    out = []
    for t in range(frames):
        meter.begin(t)
        frame = method.step(t, meter)
        bench.check_mesh(frame.xy, frame.tri)
        bench.verify_values(scene, t, frame, meter)
        out.append((frame, meter.used, dict(meter.tags)))
    return out


def image(frame, res=128):
    index, weights = bench.rasterize(frame.xy, frame.tri, res)
    return bench.interpolate(index, weights, frame.tri, frame.values)


def error(frame, light, t, res=128):
    x, y = bench.pixel_centers(res).T
    return float(np.abs(image(frame, res)-light(t, x, y)).mean())


class MeshChecks(unittest.TestCase):
    def grown(self, seed, count=200):
        s = Settings(base=4, levels=4)
        mesh, rng = Mesh(s), np.random.default_rng(seed)
        values = rng.random(mesh.width**2)
        light = lambda nodes, tag: values[nodes]                  # noise makes any wrong neighbour visible
        mesh.start(light)
        spare = np.flatnonzero(~mesh.active)
        mesh.grow(rng.permutation(spare)[:count], 10**9, light)
        return mesh

    def test_any_growth_gives_a_valid_mesh(self):
        for seed in range(8):
            mesh = self.grown(seed)
            frame = mesh.frame()
            bench.check_mesh(frame.xy, frame.tri)
            self.assertEqual(set(np.unique(mesh.tri)), set(np.flatnonzero(mesh.active)))

    def test_fill_is_the_mesh_surface(self):
        mesh = self.grown(3)
        surface, frame = mesh.fill(), mesh.frame()
        a, b, c = (frame.values[frame.tri[:, k]] for k in range(3))
        for wa, wb, wc in ((0, .5, .5), (.5, .25, .25), (.5, .5, 0)):
            at = sum(w*frame.xy[frame.tri[:, k]] for k, w in enumerate((wa, wb, wc)))*mesh.size
            whole = (at == np.rint(at)).all(1)
            self.assertGreater(whole.sum(), 50)
            x, y = at[whole].astype(int).T
            np.testing.assert_allclose(surface[y, x], (wa*a+wb*b+wc*c)[whole], atol=1e-12)

    def test_fit_takes_the_longest_affordable_start(self):
        mesh = self.grown(1, 0)
        nodes = np.random.default_rng(5).permutation(np.flatnonzero(~mesh.active))[:60]
        costs = [int((~mesh.known[mesh.closure(nodes[:k])]).sum()) for k in range(61)]
        for limit in (0, 1, 7, 40, costs[-1]-1, costs[-1]):
            want = max(k for k in range(61) if costs[k] <= limit)
            np.testing.assert_array_equal(mesh.fit(nodes, limit), mesh.closure(nodes[:want]))


class MethodChecks(unittest.TestCase):
    def test_contract_and_budget(self):
        lights = (disc(), bar, lambda t, x, y: 1., lambda t, x, y: 0., lambda t, x, y: 1+np.sin(9*x+t)*y)
        for light in lights:
            for method in methods():
                for frame, used, tags in play(method, light, 3):
                    self.assertLessEqual(used, bench.BUDGET)
                    self.assertEqual(used, sum(tags.values()))
                    if method.name != "adaptive_reuse_unlimited":
                        self.assertLessEqual(len(frame.xy), bench.BUDGET)

    def test_small_budgets(self):
        for mode in ("pilot", "reuse", "history"):
            for budget in (289, 290, 301, 700):
                for _, used, _ in play(Adaptive(mode), disc(), 3, budget):
                    self.assertLessEqual(used, budget)
        with self.assertRaises(ValueError):
            Adaptive().reset(bench.RunInfo(3, 288, bench.CELL))

    def test_every_tuning_choice_runs(self):
        for mode in DEFAULTS:
            self.assertEqual(len(set(grid(mode))), 12)
            for settings in grid(mode):
                for _, used, _ in play(Adaptive(mode, settings), disc(), 3):
                    self.assertLessEqual(used, bench.BUDGET)

    def test_only_the_oracle_is_privileged(self):
        self.assertEqual([m.name for m in methods() if m.privileged], ["adaptive_oracle"])

    def test_never_asks_for_another_frame(self):
        for method in methods():
            scene = Toy(disc())
            meter = bench.LightMeter(scene, bench.BUDGET, method.privileged)
            method.reset(bench.RunInfo())
            for t in range(4):
                meter.begin(t)
                scene.asked.clear()
                method.step(t, meter)
                self.assertEqual(set(scene.asked), {t})

    def test_the_future_changes_nothing(self):
        early = disc()
        late = lambda t, x, y: early(t, x, y) if t < 3 else np.where(y > .5, 1., .2)
        for a, b in zip(methods(), methods()):
            one, two = play(a, early, 5), play(b, late, 5)
            for k in range(3):
                np.testing.assert_array_equal(one[k][0].xy, two[k][0].xy)
                np.testing.assert_array_equal(one[k][0].values, two[k][0].values)

    def test_reset_forgets(self):
        for method in methods():
            first = play(method, disc())[-1][0]
            play(method, bar)
            again = play(method, disc())[-1][0]
            np.testing.assert_array_equal(first.xy, again.xy)
            np.testing.assert_array_equal(first.values, again.values)

    def test_a_ramp_is_exact(self):
        ramp = lambda t, x, y: .2+.5*x+.3*y
        for method in methods():
            self.assertLess(error(play(method, ramp, 2)[-1][0], ramp, 1), 1e-12)

    def test_cold_start_without_edges_fills_gaps(self):
        for mode in ("pilot", "history"):
            frame, used, _ = play(Adaptive(mode), lambda t, x, y: 1., 1)[0]
            self.assertGreater(used, 2200)
            sides = np.concatenate([frame.xy[frame.tri[:, k]]-frame.xy[frame.tri[:, k-1]] for k in range(3)])
            self.assertLessEqual(np.sqrt((sides**2).sum(1)).max(), 2**.5/32+1e-12)

    def test_current_samples_beat_the_grid_on_a_disc(self):
        light = disc()
        grid = error(play(Fixed(), light)[-1][0], light, 3)
        for method in (Adaptive("pilot"), Adaptive("reuse"), Adaptive("oracle")):
            self.assertLess(error(play(method, light)[-1][0], light, 3), grid)

    def test_lead_finds_a_bar_between_the_pilots(self):
        frame, _, tags = play(Adaptive("pilot"), bar, 4)[-1]
        self.assertGreater(tags.get("lead", 0), 0)
        self.assertGreater(frame.info["lead_hits"], 0)
        res = 128
        x, y = bench.pixel_centers(res).T
        inside = (np.abs(x-.53) < .006) & (np.abs(y-.5) < .4)
        self.assertLess(np.median(image(frame, res)[inside]), .2)

    def test_patrol_finds_a_small_spot(self):
        """1/40 wide, missed by every pilot, with another edge competing for the budget."""
        def light(t, x, y):
            return np.where((np.abs(x-.782) < .0125) & (np.abs(y-.782) < .0125), .1, disc(0)(t, x, y))
        method = Adaptive("pilot")
        laps = int(np.ceil(15*256/int(.05*bench.BUDGET)))
        found = [f.info["explore_hits"] for f, _, _ in play(method, light, laps)]
        self.assertGreater(max(found), 0)

    def test_reuse_drops_a_vanished_shadow(self):
        light = lambda t, x, y: disc(0)(t, x, y) if t < 3 else np.ones_like(x)
        frame = play(Adaptive("reuse"), light, 4)[-1][0]
        self.assertLess(error(frame, light, 3), 1e-9)

    def test_reuse_follows_slow_dimming(self):
        light = lambda t, x, y: disc(0)(t, x, y)*(1-.004*t)
        frame = play(Adaptive("reuse"), light, 6)[-1][0]
        self.assertGreater(frame.info["reused"], 0)
        shift = np.abs(frame.values-light(5, *frame.xy.T))
        self.assertLess(shift.max(), 1e-9)

    def test_reused_values_are_marked(self):
        frame = play(Adaptive("reuse"), disc(0), 4)[-1][0]
        self.assertEqual(int((frame.age == -1).sum()), frame.info["reused"])
        self.assertTrue(np.isin(frame.age, (0, -1)).all())


class MotionChecks(unittest.TestCase):
    def ring(self, center, count=80, radius=.2):
        a = 2*np.pi*np.arange(count)/count
        normal = np.stack([np.cos(a), np.sin(a)], 1)
        return Edges(center+radius*normal, normal, np.ones(count))

    def test_translation(self):
        step = np.array([.012, -.005])
        now, before = self.ring(np.array([.5, .5])+step), self.ring(np.array([.5, .5]))
        move, good = motion(now, before, .15)
        self.assertTrue(good.all())
        np.testing.assert_allclose((move*now.normal).sum(1), now.normal@step, atol=2e-3)

    def test_sides_of_a_thin_shadow_are_not_mixed(self):
        y = np.linspace(.2, .8, 30)
        def sides(x):
            at = np.concatenate([np.stack([np.full(30, x), y], 1), np.stack([np.full(30, x+.01), y], 1)])
            return Edges(at, np.repeat([[-1., 0], [1., 0]], 30, 0), np.ones(60))
        move, good = motion(sides(.52), sides(.5), .15)
        self.assertTrue(good.all())
        np.testing.assert_allclose(move, np.tile([.02, 0], (60, 1)), atol=1e-12)

    def test_nothing_to_match(self):
        none = Edges(np.empty((0, 2)), np.empty((0, 2)), np.empty(0))
        ring = self.ring(np.array([.5, .5]))
        for now, before in ((none, ring), (ring, none), (ring, None), (none, None)):
            move, good = motion(now, before, .15)
            self.assertEqual(move.shape, now.at.shape)
            self.assertFalse(good.any())


if __name__ == "__main__":
    unittest.main()

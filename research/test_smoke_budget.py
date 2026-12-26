"""Small fixtures for the cross-clip smoke comparison. No GPU or solver required."""
import unittest

from smoke_budget import SCENES, compare, recovery, report, schedules


def fixture():
    return [dict(method="rb", start="warm", scene=scene, steps=steps, ms=steps/10,
                 p95=steps/8, invalid=False, scattered=[0.01]*15)
            for steps in (8, 16) for scene in sorted(SCENES)]


class FixedSchedule(unittest.TestCase):
    def test_flash_survives_aggregation(self):
        rows = fixture()
        flash = next(r for r in rows if r["scene"] == "flash_off")
        flash["scattered"][7] = .2
        flash["p95"] = 5.
        a, b = schedules(rows)
        self.assertEqual((a["worst"], a["scene"], a["frame"]), (.2, "flash_off", 8))
        self.assertEqual(a["flash"], [.2] + [.01]*7)
        self.assertEqual(a["tail"], 5.)
        self.assertAlmostEqual(a["ms"], .8)
        self.assertEqual(b["worst"], .01)

    def test_recovery_requires_sustained_accuracy(self):
        self.assertEqual(recovery([.04, .03], .05), 0)
        self.assertEqual(recovery([.06, .02, .05, .01], .05), 3)
        self.assertIsNone(recovery([.01, .06], .05))

    def test_unreliable_reference(self):
        refs = [dict(scene=s, worst_residual=1e-6, worst_torch_residual=1e-6) for s in SCENES]
        refs[0]["worst_torch_residual"] = float("nan")
        with self.assertRaisesRegex(ValueError, "unreliable reference"):
            report(dict(references=refs))

    def test_invalid_frame_excludes_entire_schedule(self):
        for value in (None, float("nan"), float("inf"), -1):
            rows = fixture()
            rows[0]["scattered"][-1] = value
            self.assertEqual([s["steps"] for s in schedules(rows)], [16])

    def test_reject_lucky_dip_and_rounded_threshold(self):
        rows = fixture()
        self.assertEqual(next(compare(rows, .05))[2]["steps"], 8)
        self.assertFalse(next(compare(rows, .01))[1])
        rows[-1]["scattered"][0] = .08
        self.assertFalse(next(compare(rows, .05))[1])
        rows[-1]["invalid"] = True
        self.assertFalse(next(compare(rows, .05))[1])

    def test_refuse_incomplete_or_duplicate_data(self):
        rows = fixture()
        for bad in ([], rows[1:], rows + rows[:1], rows[:-1] + [dict(rows[-1], scattered=[])]):
            with self.assertRaises(ValueError):
                list(schedules(bad))


if __name__ == "__main__":
    unittest.main()

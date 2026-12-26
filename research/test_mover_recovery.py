import unittest

from mover_recovery import analyze


def fixture():
    records = {"ref-12": [1]*18, "light": [4]*18}
    for arm in ("live", "resident", "refresh-4", "refresh-24"):
        for frame in (1, 2, 3, 4, 12, 240):
            # First vertex stays two units too bright until frame 12.
            # Second has error +/-1, third is hidden. Ignore filtered RGB.
            records[f"{arm}/0/{frame}"] = (
                [3 if frame < 12 else 1]*3 + [999]*3
                + [2*(frame % 2)]*3 + [999]*9)
    meta = dict(name="crate", jump=True, moving=False, total=False, rows=[2, 5, 10],
                tags=[1]*3, seen=[1, 1, 0], phases=[240], arrays=list(records))
    return meta, sum(records.values(), [])


class Recovery(unittest.TestCase):
    def test_isolates_constant_error_and_ignores_hidden_vertices(self):
        row = analyze(*fixture())["regions"]["old"]
        self.assertEqual(row["visible"], 2)
        self.assertEqual(row["bounce_fraction"], .25)
        self.assertEqual(row["live"]["same_fraction"], .5)
        self.assertAlmostEqual(row["live"]["same_loss_fraction"], .8)
        self.assertAlmostEqual(row["live"]["scaled_rms"], (2.5**.5)/4)
        self.assertAlmostEqual(row["live"]["frame12"], .5**.5)

    def test_rejects_motion_and_incomplete_records(self):
        meta, values = fixture()
        for changed, data in [(dict(meta, moving=True), values), (meta, values[:-1]),
                              (meta, [float("nan")] + values[1:])]:
            with self.assertRaises(ValueError):
                analyze(changed, data)

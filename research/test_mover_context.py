"""Small analytic checks for the paired ceiling fields."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mover_context import analyze, contrast


class MoverContext(unittest.TestCase):
    def test_equal_weight_midpoint(self):
        a = np.full((3, 2, 3), 3.)
        row = contrast(a, a / 3)
        self.assertEqual(row["observed_delta_rms"], 2)
        self.assertEqual(row["gather_noise_rms"], 0)
        self.assertAlmostEqual(row["midpoint_rms_over_pooled"], 1 / np.sqrt(5))

    def test_opposite_noise_stays_signed(self):
        a = np.array([[[3., 3., 3.], [1., 1., 1.]]])
        row = contrast(a, np.full_like(a, 2.))
        self.assertEqual(row["delta_power"], -1)
        self.assertEqual(row["gather_noise_rms"], 1)
        self.assertIsNone(row["midpoint_rms_over_pooled"])
        self.assertIsNone(contrast(a*0, a*0)["midpoint_rms_over_pooled"])

    def test_matched_receivers_and_practical_exclusion(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            np.array([[7, 3, 5], [8, 9, 14]], dtype="<i4").tofile(path / "owner.i32")
            raw = np.zeros((2, 84), dtype="<f4")
            raw[:, 4] = 1
            raw[1, 0] = 1
            lamps = raw[:, 6:].reshape(-1, 2, 13, 3)
            for i, name in enumerate(("full-nearest", "room-nearest-cloth", "room-nearest")):
                lamps[:, :, 11] = [3, 1, 1][i]
                lamps[:, :, 12] = 100*i
                raw.tofile(path / (name + ".bin"))
            rows = analyze(path)
            self.assertEqual(rows["remove_props"]["by_kind"]["14"]["delta_power"], 4)
            self.assertEqual(rows["remove_fabric_from_empty_room"]["all"]["delta_power"], 0)
            raw[0, 4] = -1
            raw.tofile(path / "room-nearest.bin")
            with self.assertRaisesRegex(ValueError, "normals"):
                analyze(path)

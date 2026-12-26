import unittest

import numpy as np

from doorway import score, zones


class DoorwayChecks(unittest.TestCase):
    def setUp(self):
        z = np.array([[.1, 4/9, 5/9, .9, .7]])
        self.masks = zones(z, np.array([[1, 1, 1, 1, 0]], dtype=bool))
        self.truth = np.ones((1, 5, 3))

    def test_room_split_and_ceiling_exclusion(self):
        np.testing.assert_array_equal(self.masks["front"], [[1, 0, 0, 0, 0]])
        np.testing.assert_array_equal(self.masks["rear"], [[0, 0, 0, 1, 0]])

    def test_lag_uses_signed_error_on_moving_reference(self):
        prediction = self.truth.copy()
        prediction[:, 3] += .25
        prev = prediction - self.truth
        result = score(prediction + .5, self.truth + .5, self.masks, prev)
        self.assertAlmostEqual(result["rear"]["bias_Y"], .25)
        self.assertEqual(result["front"]["relative_rgb_pct"], 0)
        self.assertEqual(result["rear"]["temporal_rms_Y"], 0)
        # A dark-to-bright error reversal has identical absolute error.
        result = score(self.truth - prev, self.truth, self.masks, prev)
        self.assertAlmostEqual(result["rear"]["temporal_rms_Y"], .5)

    def test_unlit_region_remains_measurable(self):
        result = score(self.truth, self.truth * 0, self.masks)["rear"]
        self.assertIsNone(result["relative_rgb_pct"])
        self.assertAlmostEqual(result["bias_Y"], 1)
        self.assertGreater(result["mean_levels"], 0)

    def test_nonfinite_and_empty_regions_fail(self):
        with self.assertRaises(ValueError):
            score(self.truth * np.nan, self.truth, self.masks)
        with self.assertRaises(ValueError):
            score(self.truth, self.truth, {"empty": np.zeros((1, 5), dtype=bool)})


if __name__ == "__main__":
    unittest.main()

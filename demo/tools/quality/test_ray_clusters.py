import unittest

import numpy as np

from ray_clusters import features, assess, tiles


class Clusters(unittest.TestCase):
    def test_no_withheld_radiance_in_network_inputs(self):
        a = np.zeros((2, 16, 20), dtype=np.float32)
        a[..., 3] = 2
        a[..., 5] = 1
        a[..., 11] = 0.2
        a[..., 15] = 64
        a[..., 19] = 1
        b = a.copy()
        withheld = np.indices((4, 4)).sum(0).ravel() % 2 == 1
        b[:, withheld, 16:20] += 1
        for spec in (False, True):
            x, error, _, _, active = features(a, 4, spec, 0)
            changed, new_error, _, _, _ = features(b, 4, spec, 0)
            np.testing.assert_array_equal(x, changed)
            self.assertTrue(np.all(new_error > error))
            self.assertEqual(active, 32)

    def test_mixed_occupancy_falls_back_and_counts_all_rays(self):
        a = np.zeros((8, 8, 20), dtype=np.float32)
        a[..., 3] = 2
        a[..., 11] = 0.1
        a[0, 0, 11] = 0
        row = features(tiles(a, 4), 4, True, 1)
        result = assess([(*row, np.zeros(3))], .5, 4)
        self.assertEqual(result['active'], 63)
        self.assertEqual(result['eligibleTiles'], 3)
        self.assertEqual(result['selectedTiles'], 1)
        self.assertAlmostEqual(result['skippedPct'], 800/63)
        self.assertEqual(result['scores']['learned']['rms'], 0)


if __name__ == '__main__':
    unittest.main()

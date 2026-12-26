import unittest

import numpy as np

from rail import Rail, step


class CheckRail(unittest.TestCase):
    def test_track_matches_brute_force_and_restores_removed_occlusion(self):
        room = Rail(692, grid=4, cube=2, spp=64)
        first, _ = room.transport(.01, verify=True)
        for x in [.03, .16, .33, .52, .71]:
            f, fraction = room.transport(x, verify=True)
            np.testing.assert_array_equal(f, room.brute(x))
            self.assertGreater(fraction, 0)
            self.assertTrue((f >= 0).all())
            np.testing.assert_array_equal(f.sum(1), 1)
            np.testing.assert_array_equal(np.diag(f), 0)
            np.testing.assert_array_equal(f[room.wall:, room.wall:], 0)
        returned, _ = room.transport(.01)
        np.testing.assert_array_equal(returned, first)

    def test_fixed_inverse_monotone_and_nonnegative(self):
        room = Rail(741, grid=4, cube=2, spp=128)
        f, _ = room.transport(.05)
        a = np.eye(room.n) - room.rho[:, None] * f
        inverse = np.linalg.inv(a)
        x = inverse @ ((np.eye(room.n) - a) @ room.emission)
        for pos in (.06, .38, .68, .07):
            f, _ = room.transport(pos)
            t = room.rho[:, None] * f
            a, b = np.eye(room.n) - t, t @ room.emission
            for _ in range(3):
                y = step(a, b, x, inverse)
                self.assertGreaterEqual(y.min(), 0)
                self.assertLessEqual(np.linalg.norm(b - a @ y),
                                     np.linalg.norm(b - a @ x) + 1e-12)
                x = y

    def test_geometry(self):
        room = Rail(124, grid=4, cube=2, spp=32)
        with self.assertRaises(ValueError):
            room.transport(.8)


if __name__ == "__main__":
    unittest.main()

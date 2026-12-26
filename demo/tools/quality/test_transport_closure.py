import unittest
import numpy as np

from transport_closure import compare, weighted_error


def captures():
    items = []
    # One viewmodel vertex, two areas of shell, a prop and an invalid ID.
    ids = np.array([0, 1, 1, 2, 999])
    weights = np.array([50., 1., 9., 5., 60.])
    for mask, intensity in [(0, 7), (4095, 2), (1365, 3), (2730, 6)]:
        meta = dict(tag=str(mask), off=mask, path="still", scene="range", poseHash="a",
                    meshHash="b", salt=7, reference="v1", raysPerStep=6, burnIn=24,
                    field="outgoing", primary="live", saved=[48], kinds=[-1, 0, 7])
        items.append((meta, ids, weights, np.full((5, 3), intensity, dtype=float)))
    return items


class Superposition(unittest.TestCase):
    def test_bias_cancelled(self):
        arms = captures()
        arms[0][3][[0, 4]] = 30
        world = compare(arms[::-1])["results"]["world"]
        self.assertEqual(world["area_m2"], 15)
        self.assertAlmostEqual(world["combined"]["relative_rgb_pct"], 0)
        self.assertAlmostEqual(world["partial"]["luma_bias"], 0)

    def test_area_weighted_defect(self):
        arms = captures()
        arms[2][3][2] += .5
        result = compare(arms)["results"]
        self.assertAlmostEqual(result["shell"]["combined"]["luma_bias"], .45)
        self.assertAlmostEqual(result["world"]["combined"]["luma_bias"], .30)
        self.assertAlmostEqual(result["props"]["combined"]["luma_bias"], 0)

    def test_mixed_states(self):
        for key in ("meshHash", "salt", "poseHash", "saved", "off", "field", "primary"):
            arms = captures()
            arms[-1][0][key] = 123
            with self.assertRaises(ValueError):
                compare(arms)

    def test_negative_light_not_clipped(self):
        a = np.zeros((3, 3))
        b = a.copy()
        b[0, 1] = -1
        result = weighted_error(a, b, np.array([1., 1., 2.]))
        self.assertEqual(result["negative_area_pct"], 25)
        self.assertIsNone(result["relative_rgb_pct"])


if __name__ == "__main__":
    unittest.main()

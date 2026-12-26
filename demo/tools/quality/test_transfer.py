import unittest

import numpy as np

from transfer_fit import design, mapping, pack, score
from transfer_score import image_error, residual_change, worst_patch


class TransferBasis(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(421)
        self.masks = [0, 4095] + rng.choice(np.arange(1, 4095), 46, replace=False).tolist()

    def test_recovers_synthetic_illumination_on_unseen_states(self):
        rng = np.random.default_rng(311)
        for pairs in (True, False):
            basis = design(self.masks, pairs)
            unseen = design([7, 37, 316, 2911], pairs)
            expected = rng.random((basis.shape[1], 30))
            fitted = mapping(self.masks, pairs) @ (basis @ expected)
            np.testing.assert_allclose(unseen @ fitted, unseen @ expected, atol=1e-11)

    def test_pins_endpoints_even_for_nonlinear_data(self):
        for pairs in (True, False):
            t = mapping(self.masks, pairs)
            np.testing.assert_allclose(design([0, 4095], pairs) @ t, np.eye(len(self.masks))[:2], atol=1e-11)

    def test_disallows_duplicate_missing_and_rank_deficient_states(self):
        for masks in [self.masks + [0], self.masks[1:], [0, 1, 4095]]:
            with self.assertRaises(ValueError):
                mapping(masks, True)

    def test_bit_order_and_half_layout(self):
        out = design([4095, 4094, 4092, 2047], True)
        self.assertEqual(np.flatnonzero(out[0]).tolist(), [0])
        self.assertEqual(np.flatnonzero(out[1]).tolist(), [0, 1, 13])
        self.assertEqual(np.flatnonzero(out[2]).tolist(), [0, 1, 2])
        self.assertEqual(np.flatnonzero(out[3]).tolist(), [0, 12, 18])
        weights = np.arange(19 * 5 * 3).reshape(19, 5, 3)
        table = pack(weights)
        self.assertEqual(table.nbytes, 5 * 12 * 16)
        np.testing.assert_array_equal(table[:, :19, :3], weights.transpose(1, 0, 2))
        self.assertFalse(table[:, 19:].any())
        self.assertFalse(table[:, :, 3].any())

    def test_error_patch_can_cross_tile_boundaries_and_touch_last_pixel(self):
        error = np.zeros((7, 9, 3), dtype="f")
        error[4:, 6:] = -11.
        self.assertEqual(worst_patch(error.reshape(-1, 3), 9, 7, side=3),
                         dict(x=6, y=4, side=3, rmse=11.))
        error.fill(0)
        error[1:4, 2:5] = 5.
        self.assertEqual(worst_patch(error.reshape(-1, 3), 9, 7, side=3),
                         dict(x=2, y=1, side=3, rmse=5.))

    def test_temporal_metric_subtracts_true_light_change_and_ignores_static_bias(self):
        old = np.full((12, 3), 222.)
        new = np.full((12, 3), 44.)
        before = (old + 3) - old
        after = (new + 3) - new
        self.assertEqual(residual_change(before, after), 0.)
        self.assertEqual(residual_change(before, -after), 6.)

    def test_world_and_peak_display_errors(self):
        reference = np.ones((4, 3))
        values = reference.copy()
        values[0] = 0
        areas = np.array([[1., 1., 1., 1.], [1., 0., 0., 0.], [0., 1., 1., 1.]])
        self.assertEqual(score(values, reference, areas), dict(world=50, shell=100, props=0))
        self.assertEqual(image_error(255 * values, 255 * reference)["outliers_pct"], 25.)


if __name__ == "__main__":
    unittest.main()

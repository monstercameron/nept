"""Run with: python test_mixer.py"""
import unittest
import numpy as np
from mixer_score import progression, rgb9e5


class MixerTest(unittest.TestCase):
    def test_shared_exponent_error(self):
        rng = np.random.default_rng(4)
        x = rng.random((20000, 3)) * 10. ** rng.uniform(-4, 1.1, (20000, 1))
        _, y = rgb9e5(x)
        # Half a step of a nine-bit mantissa scaled by the largest channel.
        # Below the smallest exponent the step is a constant 2**-24.
        top = np.maximum(x.max(axis=1, keepdims=True), 2. ** -16)
        self.assertLess(np.max(abs(x - y) / top), 1 / 510)

    def test_edges(self):
        x = np.array([[0, 0, 0], [1, 1, 1], [.99999, .5, 0], [12, 0, 3]])
        word, y = rgb9e5(x)
        np.testing.assert_allclose(y, x, atol=.012)
        self.assertEqual(word[0] & 0x7ffffff, 0)
        # Decode the packed word independently.
        for w, row in zip(word.tolist(), y):
            scale = 2. ** ((w >> 27) - 24)
            np.testing.assert_allclose([(w >> 9 * c & 511) * scale for c in range(3)], row)

    def test_failures_never_restore_a_circuit(self):
        masks = progression([7, 2, 10, 5, 0, 9, 4, 11, 1, 6, 3, 8])
        self.assertEqual((masks[0], masks[-1], len(masks)), (0, 4095, 13))
        for a, b in zip(masks, masks[1:]):
            self.assertEqual(a & b, a)
            self.assertEqual(bin(a ^ b).count("1"), 1)


if __name__ == "__main__":
    unittest.main()

"""CPU checks that need no bake: python -B -m unittest -v test_mover"""
import tempfile, unittest
from pathlib import Path
import numpy as np
from common import AXES, HI, LO, Grid, blend_axes, ceiling, compare, encode
from learn import Net, export, loss_and_slope, restore


def normals(rng, n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class MoverTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.p = LO + self.rng.random((40, 3)) * (HI - LO)
        self.n = normals(self.rng, 40)

    def test_shape_and_clamp(self):
        self.assertEqual(encode(self.p, self.n).shape, (40, 36))
        self.assertEqual(Net(self.rng, np.ones(36)).count, 13028)
        np.testing.assert_array_equal(encode(HI[None] + 5, self.n[:1]), encode(HI[None], self.n[:1]))

    def test_gradient(self):
        net = Net(self.rng, np.linspace(.2, 2, 36))
        net.weights = [w.astype(np.float64) for w in net.weights]
        net.scale = net.scale.astype(np.float64)
        x = encode(self.p, self.n).astype(np.float64)
        target, weight = self.rng.random((40, 36)), self.rng.random((40, 36))
        guess, tape = net.forward(x)
        grads = net.backward(tape, loss_and_slope(guess, target, weight)[1])
        for w, g in zip(net.weights, grads):
            at = tuple(self.rng.integers(s) for s in w.shape)
            old, values = w[at], []
            for step in (1e-5, -1e-5):
                w[at] = old + step
                values.append(loss_and_slope(net.forward(x)[0], target, weight)[0])
            w[at] = old
            self.assertAlmostEqual((values[0] - values[1]) / 2e-5, g[at], delta=1e-6 + 1e-4 * abs(g[at]))

    def test_all_off_is_exact_zero(self):
        lamps = Net(self.rng, np.ones(36))(self.p, self.n)
        self.assertTrue((ceiling(lamps, 0xfff) == 0).all())
        np.testing.assert_allclose(ceiling(lamps, 0xfff ^ 4), lamps[:, 2])

    def test_axis_blend(self):
        flat = np.ones((40, 6, 12, 3))
        np.testing.assert_allclose(blend_axes(flat, self.n), 1)
        six = np.broadcast_to(np.arange(6.)[:, None], (6, 6, 1))
        np.testing.assert_allclose(blend_axes(six, AXES)[:, 0], np.arange(6))

    def test_grid(self):
        size = (5, 4, 6)
        k, j, i = np.meshgrid(*(np.linspace(0, 1, s) for s in size[::-1]), indexing='ij')
        ramp = (1 + i + 2*j + 3*k).ravel()
        values = np.broadcast_to(ramp[:, None, None, None], (120, 6, 12, 3))
        t = (self.p - LO) / (HI - LO)
        want = 1 + t @ [1, 2, 3]
        grid = Grid(values, np.ones(120, bool), size)
        np.testing.assert_allclose(grid(self.p, self.n)[:, 0, 0], want, rtol=3e-3)
        # A buried probe must not leak into its neighbors.
        dirty = np.ones((120, 6, 12, 3))
        dirty[50] = 1000
        valid = np.arange(120) != 50
        np.testing.assert_allclose(Grid(dirty, valid, size)(self.p, self.n), 1, rtol=1e-3)

    def test_error_measure(self):
        truth = self.rng.random((200, 3)) + .1
        row = compare(1.1 * truth, truth)
        self.assertAlmostEqual(row['rms'], .1)
        self.assertAlmostEqual(row['median'], .1)
        self.assertAlmostEqual(compare(.5 * truth, truth)['scale'], 2)

    def test_export(self):
        net = Net(self.rng, np.ones(36))
        with tempfile.TemporaryDirectory() as d:
            export(net, Path(d) / 'net.json', {})
            np.testing.assert_array_equal(restore(Path(d) / 'net.json')(self.p, self.n), net(self.p, self.n))


if __name__ == '__main__':
    unittest.main()

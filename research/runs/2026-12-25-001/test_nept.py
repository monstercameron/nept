import unittest

import torch

from rooms import Room
from solver import NePT, indirect, iterate, reference


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.room = Room(6, 10, "cpu")

    def test_geometry(self):
        r = self.room
        # Each patch center shot along its normal should reach another patch.
        hits = r.trace(r.pos + r.normal*1e-5, r.normal)
        self.assertTrue((hits >= 0).all())
        self.assertTrue((hits != torch.arange(r.count)).all())
        self.assertGreaterEqual(r.camera(128).min(), 0)
        # An inward ray from directly above the box must hit its top.
        p = (r.lo + r.hi)/2
        p[1] = .99
        self.assertEqual(r.face[r.trace(p, torch.tensor([0., -1., 0.]))], 9)

    def test_flux_and_reference(self):
        f = self.room.transport(512)
        torch.testing.assert_close(f.sum(1), torch.ones(len(f)))
        self.assertEqual(f.diagonal().sum(), 0)
        rho, e = self.room.material(3)
        f, rho, e = f[None], rho[None], e[None]
        direct = indirect(f, rho, e)
        ref = reference(f, rho, direct)
        for i in range(3):
            a = torch.eye(self.room.count) - rho[0, :, i, None]*f[0]
            exact = torch.linalg.solve(a, direct[0, :, i])
            torch.testing.assert_close(exact, ref[0, :, i])

    def test_uniform_room(self):
        f = torch.full((1, 5, 5), .2)
        rho = torch.full((1, 5, 3), .75)
        direct = torch.ones_like(rho)
        result = next(iterate(f, rho, direct, "uniform", 1))
        torch.testing.assert_close(result, direct*4)
        first = next(iterate(f, rho, direct, "bounce", 1))
        torch.testing.assert_close(first, direct)

    def test_paired_sampling_and_gradients(self):
        f = self.room.transport(128)[None]
        rho, e = self.room.material(1)
        direct = indirect(f, rho[None], e[None])
        net = NePT(stochastic=True)
        def predict():
            return list(iterate(f, rho[None], direct, net, 4, rays=8, seed=42))[-1]
        x = predict()
        torch.testing.assert_close(x, predict())
        x.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
        self.assertGreater(net.net[-1].weight.grad.norm(), 0)


if __name__ == "__main__":
    unittest.main()

import unittest

import torch
from cornell import Cornell
from moving_objects import pose
from reconstruct import Reconstruction, compile_kernels


@unittest.skipUnless(torch.cuda.is_available() and hasattr(torch.cuda, "_compile_kernel"),
                     "CUDA and NVRTC required")
class ReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernels = compile_kernels()

    def setUp(self):
        self.scene = Cornell(2, 64)
        self.scene.setup()
        self.draw = Reconstruction(self.scene, self.kernels, 195)

    def frame(self):
        return self.draw(195, 256, self.scene.rho)

    def test_no_history_across_edges_or_reset(self):
        d = self.draw
        first = self.frame()
        self.assertEqual(d.reuse.max().item(), 0)
        self.assertTrue(torch.isfinite(first).all())
        self.frame()
        allowed = (d.tags>0) & (d.tags!=3)
        self.assertGreater((d.reuse>0).sum().item(), 100)
        self.assertEqual(d.reuse[~allowed].max().item(), 0)
        d.old_tags.fill_(3)
        self.frame()
        self.assertEqual(d.reuse.max().item(), 0)
        d.reset()
        torch.testing.assert_close(first, self.frame(), atol=0, rtol=0)
        self.assertEqual(d.reuse.max().item(), 0)

    def test_motion_and_light_cut(self):
        d = self.draw
        self.frame()
        self.scene.balls.copy_(torch.tensor(pose(72, "all"), device="cuda"))
        self.frame()
        fast = d.projected[..., 2] > 10
        self.assertTrue(fast.any())
        self.assertEqual(d.reuse[fast].max().item(), 0)
        self.scene.scene[2, 2] += .03
        self.frame()
        self.assertEqual(d.reuse.max().item(), 0)
        self.assertGreaterEqual(d.budget.min().item(), 32)
        self.assertLessEqual(d.budget.max().item(), 256)

    def test_packed_predictor_and_motion_budget(self):
        d = self.draw
        d.training = True
        d.features = torch.empty_like(d.projected)
        d.plan()
        rough = (d.tags>0) & (d.tags!=3)
        w = d.weights
        hidden = torch.relu(d.features[rough] @ w[:32].view(8,4).T + w[32:40])
        expected = hidden @ w[40:48] + w[48]
        torch.testing.assert_close(d.projected[..., 3][rough], expected, atol=1e-4, rtol=1e-5)
        budget = d.budget.clone()
        d.plan(boost=True)
        self.assertTrue((d.budget[rough] == budget[rough]+32).all())
        self.assertTrue((d.budget[~rough] == budget[~rough]).all())


if __name__ == "__main__":
    unittest.main()

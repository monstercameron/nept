import unittest

import torch

from cornell import Cornell
from moving_objects import pose
from selective import PathIndex, compile_index


@unittest.skipUnless(torch.cuda.is_available() and hasattr(torch.cuda,"_compile_kernel"),
                     "CUDA with NVRTC required")
class SelectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernels=compile_index()

    def check_sequence(self,moving,states):
        # Non-multiple of 1024 exercises the partial-tile bounds.
        a=Cornell(2,96)
        a.setup()
        idx=PathIndex(a,self.kernels,moving)
        idx.update()
        self.assertEqual(idx.size.item(),0)
        for balls,fallback in states:
            a.balls.copy_(torch.tensor(balls,dtype=torch.float32,device="cuda"))
            idx.update()
            self.assertEqual(idx.cells[0].item()==-1,fallback)
            if fallback:
                self.assertEqual(idx.size.item(),a.hits.numel())
            hits=a.hits.clone()
            weights=a.weights.clone()
            a.rebuild()
            self.assertTrue(torch.equal(hits,a.hits))
            self.assertTrue(torch.equal(weights,a.weights))

    def test_jumps_partial_motion_and_fallback(self):
        start=pose(0,"all")
        far=pose(72,"all")
        outside=pose(72,"all")
        outside[2]=(.750,.166,.345,.166)
        self.check_sequence([0,1,2,3],[(far,False),(pose(36,"all"),False),
            (pose(91,"silver"),False),(outside,True),(start,True),(far,False)])

    def test_stationary_reflector_changed(self):
        self.check_sequence([2],[(pose(72,"silver"),False),(pose(36,"all"),True),
            (pose(0,"all"),True),(pose(29,"silver"),False)])


if __name__=="__main__":
    unittest.main()

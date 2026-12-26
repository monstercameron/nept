import unittest

import torch

from adaptive import FULL_HD, dimensions
from cornell import Cornell, display_rgb
from hd_camera import HDCamera
from moving_objects import pose
from shape_runtime import SELECTED, ShapeCamera


class HDTests(unittest.TestCase):
    def test_dimensions(self):
        self.assertEqual(dimensions(768),(768,768))
        self.assertEqual(dimensions(FULL_HD),(1920,1080))
        with self.assertRaises(ValueError):
            dimensions((1080,1920))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.no_grad()
    def test_wide_queue_and_reprojection(self):
        s=Cornell(8,128)
        s.setup()
        size=(432,243)
        standard=ShapeCamera(s,SELECTED,cached=False,size=size)
        hd=HDCamera(s,size=size)
        for t in (0,0,1.5,72,133):
            s.balls.copy_(torch.tensor(pose(t,"all"),device="cuda"))
            x=standard(size,256,s.rho)
            y=hd(size,256,s.rho)
            self.assertEqual(y.shape,(243,432,3))
            self.assertTrue(torch.equal(hd.tags,standard.tags))
            active=hd.budget.flatten().nonzero().flatten()
            self.assertTrue(torch.equal(active,hd.work.flatten()[:hd.total.item()].sort().values))
            self.assertEqual(hd.reuse[hd.tags<=0].max().item(),0.)
            if t==0:
                rough=(hd.tags>0)&(hd.tags!=3)
                self.assertLess(hd.projected[...,2][rough].max().item(),.001)
            rgb=hd.pack(y,False)
            self.assertTrue(torch.equal(rgb.flip(-1),hd.pack(y,True)))
            self.assertLessEqual((rgb.int()-display_rgb(x).int()).abs().max().item(),1)
        hd.profile=1
        hd(size,256,s.rho)
        self.assertLessEqual(hd.budget.max().item(),128)


if __name__=="__main__":
    unittest.main()

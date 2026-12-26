import unittest
import numpy as np
import torch

from adaptive import camera
from hd_camera import HDCamera
from orbital import Bay, BOUNDS, STRUCTURE, flight, kernel
from moving_objects import N, lamp_position


class BayGeometry(unittest.TestCase):
    def test_motion_bounds_and_clearance(self):
        self.assertEqual(flight(0),flight(N))
        bodies=np.array([flight(t/8) for t in range(N*8)])
        scales=np.array([[1,4.2,1.42],[1,3.5,1.22],[1,2.15,1.35],[1,2.7,1.15]])
        centers=bodies[:,:,:3]
        radii=bodies[:,:,3:]/scales
        self.assertTrue((centers-radii>0).all() and (centers+radii<1).all())
        for j,(xmin,zmin,xmax,zmax) in enumerate(BOUNDS):
            x,z=centers[:,j,0],centers[:,j,2]
            self.assertTrue(((x>=xmin)&(x<=xmax)&(z>=zmin)&(z<=zmax)).all())
        for lo,hi in STRUCTURE:
            nearest=np.clip(centers,np.array(lo)/9,np.array(hi)/9)
            self.assertTrue((np.linalg.norm((centers-nearest)/radii,axis=2)>1).all())
        # The canopy and its own hull overlap by design.
        for a,b in ((0,1),(0,3),(1,2),(1,3),(2,3)):
            self.assertTrue((np.abs(centers[:,a]-centers[:,b])>
                             radii[:,a]+radii[:,b]).any(axis=1).all())


@unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
class BayRender(unittest.TestCase):
    @torch.no_grad()
    def test_moving_ellipsoids_and_light(self):
        s=Bay(4,96)
        s.setup()
        idx=s.index()
        light=s.lamp()
        size=(320,180)
        draw=HDCamera(s,size=size,factory=kernel)
        trace=camera(s,kernel("adaptive_view"),32)
        for i in (0,23.5,72,103):
            s.balls.copy_(torch.tensor(flight(i),device="cuda"))
            s.scene[2,2]=2/9+lamp_position(i)/144
            idx.update()
            hits,weights=s.hits.clone(),s.weights.clone()
            s.rebuild()
            self.assertTrue(torch.equal(hits,s.hits) and torch.equal(weights,s.weights))
            if i==0 or i==72:
                torch.testing.assert_close(s.e,light(lamp_position(i)))
            cache=s.transport(light(lamp_position(i)))
            rgb=draw(size,256,cache)
            self.assertTrue(torch.isfinite(rgb).all())
            static=draw.budget==0
            self.assertGreater(static.float().mean().item(),.5)
            reference=trace(size,32,cache)
            torch.testing.assert_close(rgb[static],reference[static],rtol=1e-4,atol=2e-5)


if __name__=="__main__":
    unittest.main()

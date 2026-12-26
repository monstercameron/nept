import unittest
from moving_objects import pose, MODES, N, SPHERES, lamp_position


class MotionTests(unittest.TestCase):
    def test_closed_paths_and_contacts(self):
        for mode,count in zip(MODES,(0,1,4)):
            self.assertEqual(pose(0,mode),SPHERES)
            self.assertEqual(pose(N,mode),SPHERES)
            # pose checks object and wall collisions and plinth support.
            states=[pose(i,mode) for i in range(N)]
            changed=[any(frame[j]!=ball for frame in states) for j,ball in enumerate(SPHERES)]
            self.assertEqual(sum(changed),count)
            for frame in states:
                for _,y,_,r in frame[2:]:
                    self.assertAlmostEqual(y,r)

    def test_lamp_matches_previous_sequence(self):
        self.assertEqual(lamp_position(N),0)
        self.assertEqual(lamp_position(24),12)
        for i in range(N):
            self.assertEqual(lamp_position(i),lamp_position(i+48))


if __name__=="__main__":
    unittest.main()

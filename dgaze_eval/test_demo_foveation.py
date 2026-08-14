#!/usr/bin/env python3
# Tests for demo_foveation.py gaze->pixel projection (the accuracy-sensitive coordinate math).
#   python3 -m unittest test_demo_foveation -v
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demo_foveation as dfv


class TestGazeToPx(unittest.TestCase):
    def test_centre_maps_to_centre(self):
        p = dfv.gaze_to_px(np.array([[0.0, 0.0]]), 512, 90)
        self.assertAlmostEqual(p[0, 0], 256, places=4)
        self.assertAlmostEqual(p[0, 1], 256, places=4)

    def test_yaw_right_pitch_up(self):
        p = dfv.gaze_to_px(np.array([[10.0, 10.0]]), 512, 90)
        self.assertGreater(p[0, 0], 256)          # +yaw -> right
        self.assertLess(p[0, 1], 256)             # +pitch -> up (smaller image y)

    def test_symmetry(self):
        pr = dfv.gaze_to_px(np.array([[15.0, 0.0]]), 512, 90)[0, 0]
        pl = dfv.gaze_to_px(np.array([[-15.0, 0.0]]), 512, 90)[0, 0]
        self.assertAlmostEqual(pr - 256, 256 - pl, places=4)   # mirror around centre

    def test_stays_in_frame_and_clips(self):
        p = dfv.gaze_to_px(np.array([[80.0, -80.0]]), 512, 90)  # beyond FOV/2 -> clipped, still finite/in-ish
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(0 <= p[0, 0] <= 512)

    def test_batch_shape(self):
        p = dfv.gaze_to_px(np.zeros((5, 2)), 256, 90)
        self.assertEqual(p.shape, (5, 2))


if __name__ == "__main__":
    unittest.main()

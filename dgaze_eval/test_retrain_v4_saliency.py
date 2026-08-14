#!/usr/bin/env python3
# Tests for retrain_dgaze_v4_saliency.py — focuses on saliency->window alignment (the new logic).
#   python3 -m unittest test_retrain_v4_saliency -v
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import retrain_dgaze_v4_saliency as v4


class TestAlignSaliency(unittest.TestCase):
    def setUp(self):
        # 5 frames at t = 0,100,200,300,400 ms; map k is a constant array of value k (easy to identify)
        self.t = np.array([0., 100., 200., 300., 400.])
        self.maps = np.stack([np.full((2, 2), k, np.float32) for k in range(5)])   # (5,2,2)

    def which(self, feat_row, half):        # recover which frame index a half came from (constant maps)
        return int(round(feat_row[:4][0] if half == 0 else feat_row[4:][0]))

    def test_current_and_past_lookup(self):
        # window current-time 0.35 s, t0=0 -> abs 350 ms -> current frame @300 (idx3); 350-250=100 -> idx1
        feat = v4.align_saliency(np.array([0.35]), 0.0, self.t, self.maps)
        self.assertEqual(feat.shape, (1, 8))                # 2 maps x 4 px
        self.assertEqual(self.which(feat[0], 0), 3)         # current
        self.assertEqual(self.which(feat[0], 1), 1)         # ~250 ms earlier

    def test_t0_offset_applied(self):
        # t0=1000 ms shifts the query; window @0.0 s -> abs 1000 ms -> newest frame (idx4)
        feat = v4.align_saliency(np.array([0.0]), 1000.0, self.t, self.maps)
        self.assertEqual(self.which(feat[0], 0), 4)

    def test_before_first_frame_clips_to_zero(self):
        # abs -50 ms (before frame 0) -> both maps clip to idx 0, no negative index
        feat = v4.align_saliency(np.array([-0.05]), 0.0, self.t, self.maps)
        self.assertEqual(self.which(feat[0], 0), 0)
        self.assertEqual(self.which(feat[0], 1), 0)

    def test_batch_shape_dtype(self):
        feat = v4.align_saliency(np.array([0.1, 0.4]), 0.0, self.t, self.maps)
        self.assertEqual(feat.shape, (2, 8))
        self.assertEqual(feat.dtype, np.float32)

    def test_real_size_gives_1152(self):
        maps = np.random.rand(10, 24, 24).astype(np.float32)
        t = np.arange(10) * 100.0
        feat = v4.align_saliency(np.array([0.5, 0.9]), 0.0, t, maps)
        self.assertEqual(feat.shape, (2, 1152))             # 2 x 24 x 24


class TestPrepReturnsAlignmentKeys(unittest.TestCase):
    def test_prep_exposes_t_and_t0(self):
        # v4 relies on v2.prep returning grid times 't' and record-start offset 't0'
        import glob, retrain_dgaze_v2 as v2
        csvs = glob.glob(os.path.expanduser("~/Desktop/headset_data/dataset/*_P0026.csv"))
        if not csvs:
            self.skipTest("no P0026 csv available")
        d = v2.prep(csvs[0])
        self.assertIn("t", d); self.assertIn("t0", d)
        self.assertEqual(len(d["t"]), d["n"])               # one grid time per grid row
        self.assertTrue(np.isfinite(d["t0"]))


if __name__ == "__main__":
    unittest.main()

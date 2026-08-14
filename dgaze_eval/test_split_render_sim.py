#!/usr/bin/env python3
# Tests for split_render_sim.py rendering model (pure functions).
#   python3 -m unittest test_split_render_sim -v
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import split_render_sim as sr


class TestRenderModel(unittest.TestCase):
    def test_required_R_is_percentile_plus_margins(self):
        err = np.arange(101, dtype=float)                 # p95 = 95
        R = sr.required_R(err, 95, fovea=2.5, tracker=1.0)
        self.assertAlmostEqual(R, 95 + 2.5 + 1.0, places=6)

    def test_smaller_error_gives_smaller_region(self):
        good = np.full(1000, 2.0); bad = np.full(1000, 5.0)
        self.assertLess(sr.required_R(good, 99), sr.required_R(bad, 99))

    def test_coverage_matches_definition(self):
        err = np.array([0., 1., 2., 3., 4.])              # R - margins = 6 - 3.5 = 2.5 -> err<=2.5 : 3/5
        self.assertAlmostEqual(sr.coverage(err, R=6.0, fovea=2.5, tracker=1.0), 0.6, places=6)

    def test_coverage_increases_with_R(self):
        err = np.random.RandomState(0).rand(1000) * 10
        self.assertLessEqual(sr.coverage(err, 5), sr.coverage(err, 12))

    def test_bandwidth_saving_area_law(self):
        # halving the radius -> area/bandwidth drops to 1/4 -> 75% saving
        self.assertAlmostEqual(sr.bandwidth_saving(10.0, 5.0), 0.75, places=6)
        self.assertAlmostEqual(sr.bandwidth_saving(10.0, 10.0), 0.0, places=6)   # no change
        self.assertLess(sr.bandwidth_saving(10.0, 12.0), 0.0)                    # larger region = negative

    def test_prediction_beats_persistence_gives_positive_saving(self):
        pred = np.full(1000, 3.0); persist = np.full(1000, 5.0)                  # prediction is tighter
        Rp, Rper = sr.required_R(pred, 95), sr.required_R(persist, 95)
        self.assertGreater(sr.bandwidth_saving(Rper, Rp), 0.0)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
# Tests for error_distribution.py pure logic (percentiles + cache round-trip).
#   python3 -m unittest test_error_distribution -v
import os, tempfile, unittest
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import error_distribution as ed


class TestErrorDistribution(unittest.TestCase):
    def test_pct_summary_values(self):
        s = ed.pct_summary(np.arange(101.0))                 # 0..100
        self.assertEqual(s["n"], 101)
        self.assertAlmostEqual(s["median"], 50.0)
        self.assertAlmostEqual(s["mean"], 50.0)
        self.assertAlmostEqual(s["p95"], 95.0)
        self.assertAlmostEqual(s["p99"], 99.0)

    def test_right_skew_detected(self):
        e = np.concatenate([np.full(900, 2.0), np.full(100, 40.0)])   # many small, few huge
        s = ed.pct_summary(e)
        self.assertGreater(s["mean"], s["median"])           # right-skew: mean pulled above median
        self.assertLess(s["p50"], s["p99"])                  # long tail

    def test_save_load_roundtrip(self):
        errs = {100: {"predicted": np.arange(10.0), "persistence": np.arange(10.0) + 1},
                300: {"predicted": np.random.rand(20), "persistence": np.random.rand(20)}}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "e.npz")
            ed.save_errors(p, errs)
            back = ed.load_errors(p)
            self.assertEqual(sorted(back), [100, 300])
            self.assertTrue(np.array_equal(back[100]["predicted"], errs[100]["predicted"]))
            self.assertTrue(np.array_equal(back[300]["persistence"], errs[300]["persistence"]))


if __name__ == "__main__":
    unittest.main()

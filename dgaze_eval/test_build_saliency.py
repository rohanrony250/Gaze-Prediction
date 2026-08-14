#!/usr/bin/env python3
# Tests for build_saliency.py (stdlib unittest -> no pytest needed).
#   python3 -m unittest test_build_saliency -v
import os, tempfile, unittest
import numpy as np
from PIL import Image
import build_saliency as bs


class TestBuildSaliency(unittest.TestCase):

    def test_parse_ts(self):
        self.assertEqual(bs.parse_ts("frame_000249_31136.jpg"), 31136.0)  # picks the trailing stamp
        self.assertEqual(bs.parse_ts("frame_000000_0.jpg"), 0.0)
        with self.assertRaises(ValueError):
            bs.parse_ts("frame_no_stamp.png")

    def test_list_frames_sorted_and_filtered(self):
        with tempfile.TemporaryDirectory() as d:
            for t in (500, 100, 300):
                Image.new("RGB", (8, 8)).save(os.path.join(d, f"frame_0_{t}.jpg"))
            open(os.path.join(d, "notes.txt"), "w").close()               # non-jpg ignored
            self.assertEqual([t for t, _ in bs.list_frames(d)], [100.0, 300.0, 500.0])

    def test_to_grid_shape_and_range(self):
        g = bs.to_grid(np.random.rand(70, 90).astype(np.float32), size=24)
        self.assertEqual(g.shape, (24, 24))
        self.assertGreaterEqual(g.min(), 0.0)
        self.assertLessEqual(g.max(), 1.0)

    def test_to_grid_constant_is_zero(self):
        g = bs.to_grid(np.full((40, 40), 5.0, np.float32), size=24)       # no divide-by-zero
        self.assertTrue(np.all(g == 0.0) and not np.isnan(g).any())

    def test_spectral_saliency_finite_and_nonflat(self):
        img = np.zeros((64, 64), np.float32); img[28:36, 28:36] = 255.0   # a bright blob
        s = bs.spectral_saliency(img)
        self.assertTrue(np.isfinite(s).all())
        self.assertGreater(s.max(), s.min())                             # detects the novelty

    def test_process_session_sorts_and_roundtrips(self):
        stub = lambda imgs: [im[..., 0].astype(np.float32) for im in imgs]   # batched deterministic 2D
        grad = np.tile(np.linspace(0, 255, 16, dtype=np.uint8), (16, 1))  # non-constant
        with tempfile.TemporaryDirectory() as d:
            for i, t in enumerate((300, 100, 200)):
                Image.fromarray(np.dstack([grad] * 3)).save(os.path.join(d, f"frame_{i:06d}_{t}.jpg"))
            ts, maps = bs.process_session(d, model_fn=stub, size=24)
            self.assertEqual(list(ts), [100.0, 200.0, 300.0])            # sorted by time
            self.assertEqual(maps.shape, (3, 24, 24))
            self.assertEqual(maps.dtype, np.float32)
            self.assertTrue((maps >= 0).all() and (maps <= 1).all())
            self.assertGreater(maps.max(), 0.0)                          # gradient -> non-degenerate
            out = os.path.join(d, "s.npz"); np.savez_compressed(out, t_ms=ts, maps=maps)
            z = np.load(out)
            self.assertTrue(np.array_equal(z["t_ms"], ts) and np.array_equal(z["maps"], maps))

    def test_make_model_spectral_and_unknown(self):
        fn = bs.make_model("spectral")                              # deepgaze not loaded here (heavy)
        out = fn([np.random.randint(0, 255, (32, 40, 3), dtype=np.uint8)])   # batched: list -> list
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].ndim, 2)
        self.assertTrue(np.isfinite(out[0]).all())
        with self.assertRaises(ValueError):
            bs.make_model("nope")

    def test_end_to_end_default_spectral_model(self):
        with tempfile.TemporaryDirectory() as d:
            arr = np.zeros((32, 32, 3), np.uint8); arr[12:20, 12:20] = 255
            Image.fromarray(arr).save(os.path.join(d, "frame_000000_50.jpg"))
            ts, maps = bs.process_session(d, size=24)                    # real spectral model
            self.assertEqual(maps.shape, (1, 24, 24))
            self.assertTrue(np.isfinite(maps).all())
            self.assertTrue((maps >= 0).all() and (maps <= 1).all())


if __name__ == "__main__":
    unittest.main()

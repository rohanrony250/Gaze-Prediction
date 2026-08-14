#!/usr/bin/env python3
"""Tests for the pure helpers in dataset_table.py (no headset data required)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dataset_table as dt  # noqa: E402


def test_latex_rows_formats_and_escapes_thousands():
    rows = [{"pid": "P0021", "n_grid": 85893, "dur": 859.3, "valid": 93.94,
             "objpct": 96.4, "hmovpct": 24.2}]
    out = dt.latex_rows(rows)
    assert out == "P0021 & 85{,}893 & 859 & 93.9 & 96 & 24 \\\\", out


def test_summarise_aggregates(monkeypatch=None):
    """summarise() must average percentages per session and sum durations."""
    fake = {"a.csv": {"n_grid": 100, "dur": 60.0, "valid": 90.0, "objpct": 80.0, "hmovpct": 20.0},
            "b.csv": {"n_grid": 300, "dur": 120.0, "valid": 100.0, "objpct": 60.0, "hmovpct": 40.0}}
    dt.qcs.qc = lambda p: dict(fake[os.path.basename(p)])
    dt.v2.participant_of = lambda p: os.path.basename(p)[0].upper()
    rows, agg = dt.summarise(list(fake))
    assert [r["pid"] for r in rows] == ["A", "B"]
    assert agg == {"n": 2, "samples": 400, "minutes": 3.0, "valid": 95.0,
                   "obj": 70.0, "hmov": 30.0, "min_valid": 90.0}, agg


def test_frame_enabled_uses_saliency_npz(tmp_path=None):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        dt.HEADSET = d
        open(os.path.join(d, "saliency_gaze_data_1_P01.npz"), "w").close()
        assert dt.frame_enabled("/x/gaze_data_1_P01.csv")
        assert not dt.frame_enabled("/x/gaze_data_2_P02.csv")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

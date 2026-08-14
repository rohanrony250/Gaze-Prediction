#!/usr/bin/env python3
"""Tests for the log parsers: synthetic fixtures + a shape check on the real logs."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import logs  # noqa: E402

EVAL = os.path.join(HERE, "..", "..", "dgaze_eval")

LOPO_FIXTURE = """\
[fold 1/2] test=P01 (1 sess)  val=P02  train=1 sess
    +100ms: DGaze=2.20  lin=2.41  persist=2.36
    +300ms: DGaze=5.15  lin=5.89  persist=5.47
[fold 2/2] test=P02 (1 sess)  val=P01  train=1 sess
    +100ms: DGaze=3.00  lin=3.15  persist=3.35
    +300ms: DGaze=7.00  lin=7.27  persist=7.44
"""

REGION_FIXTURE = """\
+100 ms latency  (n=668,915)
  95% coverage:  R_pred= 15.1  R_persist= 15.9  R_fixed= 29.5 deg   bandwidth vs persist=+10%  vs fixed=+74%
  99% coverage:  R_pred= 24.7  R_persist= 25.7  R_fixed= 39.3 deg   bandwidth vs persist= +7%  vs fixed=+60%
+300 ms latency  (n=666,114)
  95% coverage:  R_pred= 23.5  R_persist= 25.1  R_fixed= 29.5 deg   bandwidth vs persist=+13%  vs fixed=+37%
"""


def _tmp(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".log", delete=False)
    f.write(text)
    f.close()
    return f.name


def test_parse_lopo_fixture():
    r = logs.parse_lopo(_tmp(LOPO_FIXTURE))
    assert sorted(r) == [100, 300]
    assert r[100]["P01"] == (2.20, 2.41, 2.36)
    assert r[300]["P02"] == (7.00, 7.27, 7.44)
    assert abs(logs.mean_of(r, 100, 0) - 2.60) < 1e-9


def test_parse_region_fixture():
    r = logs.parse_region(_tmp(REGION_FIXTURE))
    assert r[100][95] == (15.1, 15.9, 29.5, 10.0, 74.0)
    assert r[300][95] == (23.5, 25.1, 29.5, 13.0, 37.0)
    assert 99 not in r[300]


def test_real_logs_have_expected_shape():
    base = logs.parse_lopo(os.path.join(EVAL, "lopo_0624_0836.log"))
    ior = logs.parse_lopo(os.path.join(EVAL, "abl_ior_lopo_0625_1041.log"))
    reg = logs.parse_region(os.path.join(EVAL, "phase6_lopo_0708_1206.log"))
    for r in (base, ior):
        assert sorted(r) == [100, 150, 300]
        assert all(len(r[ms]) == 16 for ms in r), {ms: len(r[ms]) for ms in r}
    assert sorted(reg) == [100, 150, 300]
    assert all(sorted(reg[ms]) == [95, 99] for ms in reg)
    # the headline numbers in the report must come out of the logs unchanged
    assert round(logs.mean_of(base, 100, 0), 2) == 2.82
    assert round(logs.mean_of(base, 300, 0), 2) == 6.30
    assert round(logs.mean_of(ior, 100, 0), 2) == 2.67


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

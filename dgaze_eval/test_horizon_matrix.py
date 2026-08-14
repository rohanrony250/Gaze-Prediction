#!/usr/bin/env python3
"""Guards the window construction behind the horizon-mismatch (jitter) matrix.

The claim the matrix rests on is that a model scored at several arrival times is scored
on *identical inputs*, so a difference between arrival times cannot come from a
difference in which frames were tested. That is a property of windows_multi, and it is
checkable on synthetic data without training anything.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import retrain_dgaze_v2 as r  # noqa: E402

HS = [10, 15, 30]


def session(n=400, invalid=()):
    """A synthetic prepped session whose gaze channel is a known ramp, so a target
    lifted at cur+h is identifiable by value alone."""
    F = np.zeros((n, r.NF), np.float32)
    F[:, 0] = np.arange(n)          # gaze x = sample index
    F[:, 1] = -np.arange(n)         # gaze y = -index
    valid = np.ones(n, bool)
    for i in invalid:
        valid[i] = False
    return dict(F=F, gvx=np.zeros(n), gvy=np.zeros(n), valid=valid, n=n,
                t=np.arange(n) * r.DT, t0=0.0)


def test_inputs_are_identical_across_arrival_times():
    """The whole point: one window set, several targets."""
    X, cur, futs = r.windows_multi(session(), HS)
    assert len(X) > 0
    assert set(futs) == set(HS)
    for h in HS:
        assert len(futs[h]) == len(X) == len(cur)


def test_target_is_lifted_at_the_right_offset():
    X, cur, futs = r.windows_multi(session(), HS)
    for h in HS:
        # gaze x is the sample index, so target - current must be exactly h everywhere
        assert np.allclose(futs[h][:, 0] - cur[:, 0], h), h
        assert np.allclose(futs[h][:, 1] - cur[:, 1], -h), h


def test_window_count_is_set_by_the_largest_horizon():
    """A window usable at 100 ms but not at 300 ms must be dropped from all three, or
    the 300 ms column would be scored on an easier subset than the 100 ms column."""
    n = 400
    X, _, _ = r.windows_multi(session(n), HS)
    assert len(X) == n - r.SEQ + 1 - max(HS)


def test_invalidity_at_the_long_target_drops_the_window_from_the_short_column_too():
    """The property the matrix depends on, and the one a per-horizon windows() call does
    NOT have. Invalidate the sample that is only the +300 ms target of window c: a naive
    +100 ms window set still contains c, because c+10 is fine. windows_multi must drop it
    from every column, or the +100 ms and +300 ms cells are scored on different frames."""
    c = r.SEQ - 1                       # first usable window
    d = session(400, invalid=(c + max(HS),))

    _, cur_naive, _, _ = r.windows(d, min(HS))
    assert (cur_naive[:, 0] == c).any(), "the naive short-horizon set should still hold c"

    _, cur_multi, _ = r.windows_multi(d, HS)
    assert not (cur_multi[:, 0] == c).any(), "windows_multi must drop c from every column"


def test_one_invalid_sample_drops_every_window_touching_it():
    """It is dropped once as a window's own end point and once per horizon as a target."""
    n = 400
    base, _, _ = r.windows_multi(session(n), HS)
    victim = 200                        # far from either edge, so all roles are in range
    hurt, _, _ = r.windows_multi(session(n, invalid=(victim,)), HS)
    assert len(hurt) == len(base) - (1 + len(HS))


def test_single_horizon_agrees_with_the_original_windows():
    """windows_multi must not quietly disagree with windows() about what a window is."""
    d = session()
    h = 30
    Xa, cura, futa, _ = r.windows(d, h)
    Xb, curb, futb = r.windows_multi(d, [h])
    assert np.array_equal(Xa, Xb)
    assert np.array_equal(cura, curb)
    assert np.array_equal(futa, futb[h])


def test_rerecordings_are_excluded_so_folds_stay_person_disjoint():
    """The frame-enabled sessions are the same humans under new ids. If they reach a LOPO
    sweep, a person sits on both sides of the split and every accuracy number is
    optimistic. This guards the default that keeps the cohort at the published 16.
    Skipped where the dataset is not present."""
    import glob
    csvs = sorted(glob.glob(os.path.expanduser("~/Desktop/headset_data/dataset/*.csv")))
    if not csvs:
        print("  (skipped: dataset not on this machine)")
        return
    kept = {r.participant_of(c) for c in csvs if not r.is_rerecording(c)}
    dropped = {r.participant_of(c) for c in csvs if r.is_rerecording(c)}
    assert kept and not (kept & dropped), "kept and excluded cohorts must not overlap"
    assert len(kept) == 16, f"expected the 16-participant main cohort, got {len(kept)}"


def test_object_ablation_zeroes_only_the_object_channels():
    """The ablation must remove object geometry and nothing else. Gaze (0-1) and head
    velocity (2-3) must survive untouched, or the comparison measures something other
    than the value of object geometry."""
    d = session()
    d["F"][:, :] = 7.0                       # every channel non-zero and identifiable
    try:
        r.ZERO_FEATS = list(r.OBJ_FEATS)
        X, _, _, _ = r.windows(d, 10)
        v = X.reshape(len(X), r.SEQ, r.NF)
        assert (v[:, :, r.OBJ_FEATS] == 0).all(), "object channels must be zeroed"
        assert (v[:, :, 0:4] == 7.0).all(), "gaze and head velocity must be untouched"
    finally:
        r.ZERO_FEATS = []


def test_object_ablation_leaves_targets_and_linear_features_intact():
    """Zeroing applies to the model input only. The persistence and ridge baselines are
    computed from other arrays and must be identical between arms -- the sweep asserts
    this at runtime, and this pins it at the window level."""
    d = session()
    d["F"][:, r.OBJ_FEATS] = 5.0             # non-zero, so zeroing is observable
    base_X, base_cur, base_fut, base_lin = r.windows(d, 10)
    try:
        r.ZERO_FEATS = list(r.OBJ_FEATS)
        abl_X, abl_cur, abl_fut, abl_lin = r.windows(d, 10)
    finally:
        r.ZERO_FEATS = []
    assert np.array_equal(base_cur, abl_cur)          # persistence prediction
    assert np.array_equal(base_fut, abl_fut)          # ground truth
    assert np.array_equal(base_lin, abl_lin)          # ridge baseline features
    assert not np.array_equal(base_X, abl_X)          # but the model input did change


def test_object_ablation_is_off_by_default():
    """A stray global would silently ablate every other experiment in this file."""
    assert r.ZERO_FEATS == []
    d = session()
    d["F"][:, :] = 3.0
    X, _, _, _ = r.windows(d, 10)
    assert (X == 3.0).all()


def test_short_session_yields_no_windows_rather_than_crashing():
    X, cur, futs = r.windows_multi(session(n=r.SEQ + 5), HS)
    assert len(X) == 0 and len(cur) == 0
    assert all(len(futs[h]) == 0 for h in HS)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

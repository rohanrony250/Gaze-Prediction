#!/usr/bin/env python3
# Where does the signal for the gaze residual actually come from?
#
# The object-geometry ablation shows those channels harm accuracy at short horizons and
# break even by 300 ms. This measures the reason directly, without training anything:
# how strongly does each candidate input correlate with the quantity the model has to
# predict -- the CHANGE in gaze over the horizon?
#
# Two candidates are compared at each horizon:
#   gaze velocity  -- what the eye is already doing (available from the gaze channel)
#   object offset  -- the angular offset from current gaze to the nearest object
#                     (the whole point of the object-geometry channels)
#
# The third column restricts the object offset to frames where gaze is already ON an
# object, which is the most favourable case it can be given.
#
#   python3 predictive_signal.py | tee signal_$(date +%m%d_%H%M).log

import glob
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import retrain_dgaze_v2 as v2  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
ON_OBJECT_DEG = 5.0


def corr(a, b):
    """|Pearson r|, guarding the degenerate cases."""
    if len(a) < 2 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return float("nan")
    return abs(float(np.corrcoef(a, b)[0, 1]))


def collect(files, h):
    """-> (gaze-velocity r, object-offset r, object-offset r on-object, on-object frac).

    Correlations are computed per gaze axis and averaged, so neither the horizontal nor
    the vertical component alone drives the result."""
    gv = [[], []]
    off = [[], []]
    res = [[], []]
    on = []
    for f in files:
        d = v2.prep(f)
        F, valid, n = d["F"], d["valid"], d["n"]
        i = np.arange(0, n - h)
        keep = valid[i] & valid[i + h] & (F[i, 6] != 0)      # object slot 1 occupied
        i = i[keep]
        if not len(i):
            continue
        ang = np.hypot(F[i, 4] - F[i, 0], F[i, 5] - F[i, 1])
        on.append(ang < ON_OBJECT_DEG)
        for ax, (g, o) in enumerate(((0, 4), (1, 5))):        # x uses obj angX, y angY
            res[ax].append(F[i + h, g] - F[i, g])             # the residual to predict
            gv[ax].append(np.gradient(F[:, g])[i] / v2.DT)    # current gaze velocity
            off[ax].append(F[i, o] - F[i, g])                 # gaze -> object offset
    on = np.concatenate(on)
    rv, ro, ron = [], [], []
    for ax in (0, 1):
        r_, g_, o_ = (np.concatenate(x[ax]) for x in (res, gv, off))
        rv.append(corr(g_, r_))
        ro.append(corr(o_, r_))
        ron.append(corr(o_[on], r_[on]))
    return np.mean(rv), np.mean(ro), np.mean(ron), float(on.mean()), len(on)


def main():
    pats = sys.argv[1:] or ["~/Desktop/headset_data/dataset/*.csv"]
    files = sorted({f for p in pats for f in glob.glob(os.path.expanduser(p))})
    files = [f for f in files if not v2.is_rerecording(f)]
    if not files:
        print("no files matched", pats)
        return
    print("=" * 78)
    print("Predictive signal for the gaze residual (no training; correlation only)")
    print(f"{len(files)} sessions, main cohort only; r averaged over the two gaze axes")
    print("=" * 78)
    print(f"{'horizon':<10}{'gaze_velocity':>15}{'object_offset':>15}"
          f"{'offset_on_object':>18}{'frames':>12}")
    for ms in v2.HOR_MS:
        rv, ro, ron, frac, n = collect(files, ms // int(v2.DT * 1000))
        print(f"+{ms}ms{'':<5}{rv:>15.3f}{ro:>15.3f}{ron:>18.3f}{n:>12,}")
    print(f"\non-object frames (gaze within {ON_OBJECT_DEG:.0f} deg of nearest): "
          f"{100 * frac:.1f}%")


if __name__ == "__main__":
    main()

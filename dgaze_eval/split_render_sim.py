#!/usr/bin/env python3
# split_render_sim.py
# Phase 6: does gaze prediction shrink the high-quality (foveal) region for split remote rendering?
#
# In split remote rendering a frame is rendered latency L before it's displayed, so the high-quality
# region must be placed where the gaze WILL be at display time. Per policy we measure the POINTING
# ERROR = angular distance between the true gaze at display time and the region centre:
#     fixed        centre = screen centre      -> error = gaze eccentricity
#     persistence  centre = current gaze        -> error = gaze drift over L
#     predicted    centre = v2-predicted gaze   -> error = model prediction error
# A high-quality region of angular radius R covers the fovea when  error <= R - FOVEA - TRACKER, so the
# region needed to cover the fovea for C% of frames is  R(C) = pC(error) + FOVEA + TRACKER, and its
# bandwidth/compute scales as R^2. Prediction's win = a smaller R (less bandwidth) for the same coverage.
#
# Per-frame errors come from the held-out v2 predictor (reuses retrain_dgaze_v2.train_eval).
#
#   python3 split_render_sim.py            # single held-out split (fast)
#   python3 split_render_sim.py --lopo     # pooled over all leave-one-participant-out folds

import sys, os, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import retrain_dgaze_v2 as v2

FOVEA = 2.5           # deg, high-acuity foveal radius
TRACKER = 1.0         # deg, eye-tracker error
COVER = [95, 99]      # target foveal-coverage percentiles
HEADSET = os.path.expanduser("~/Desktop/headset_data")
DATASET = f"{HEADSET}/dataset/*.csv"


def _is_rerecording(csv):
    """The frame-enabled (saliency) sessions are RE-RECORDINGS of people already in the original wave;
    keeping both would leak the same person across train/test in LOPO. So Phase 6 excludes them and
    uses the 16 distinct original participants. (Frame-enabled == has a saliency .npz.)"""
    return os.path.exists(f"{HEADSET}/saliency_{os.path.basename(csv).replace('.csv', '')}.npz")


# ---- rendering model (pure, tested) ----------------------------------------
def required_R(err, C, fovea=FOVEA, tracker=TRACKER):
    """High-quality region radius (deg) to cover the fovea for C% of frames."""
    return float(np.percentile(err, C)) + fovea + tracker


def coverage(err, R, fovea=FOVEA, tracker=TRACKER):
    """Fraction of frames whose fovea fits inside a region of radius R."""
    return float(np.mean(np.asarray(err) <= R - fovea - tracker))


def bandwidth_saving(R_ref, R):
    """Relative bandwidth saving of region R vs R_ref (high-quality area ~ R^2)."""
    return 1.0 - (R / R_ref) ** 2


# ---- per-frame errors from the held-out predictor --------------------------
def policy_errors(lopo):
    csvs = [c for c in sorted(glob.glob(DATASET)) if not _is_rerecording(c)]   # 16 distinct participants
    groups = {}
    for i, c in enumerate(csvs):
        groups.setdefault(v2.participant_of(c), []).append(i)
    sess = [v2.prep(c) for c in csvs]
    ranked = sorted(groups, key=lambda p: -sum(sess[i]["n"] for i in groups[p]))
    folds = [(tp, next(p for p in ranked if p != tp)) for tp in ranked] if lopo else [(ranked[0], ranked[1])]
    print(f"{len(csvs)} sessions, {len(groups)} participants; {len(folds)} fold(s) x {len(v2.HOR_MS)} horizons",
          flush=True)
    pooled = {ms: {"predicted": [], "persistence": [], "fixed": []} for ms in v2.HOR_MS}
    for fi, (tp, vp) in enumerate(folds, 1):
        tr, va, te = v2.split_by(sess, groups, tp, vp)
        for ms in v2.HOR_MS:
            r = v2.train_eval(tr, va, te, ms // int(v2.DT * 1000))
            pooled[ms]["predicted"].append(r["DGaze v2 (residual)"])
            pooled[ms]["persistence"].append(r["persistence"])
            pooled[ms]["fixed"].append(r["fixed (centre)"])
        print(f"  [{fi}/{len(folds)}] test={tp} done", flush=True)
    return {ms: {k: np.concatenate(v) for k, v in pooled[ms].items()} for ms in v2.HOR_MS}


def main():
    argv = sys.argv[1:]
    for a in argv:
        if a.startswith("--") and a not in ("--lopo", "--ablate-objects"):
            print(f"unknown option {a}\n  known: --lopo --ablate-objects")
            return
    # The object-geometry channels harm accuracy at short horizons (see the ablation),
    # so the predictor the results chapter reports is the four-channel one. Zeroing them
    # here reuses the same capacity-matched mechanism the ablation validated.
    if "--ablate-objects" in argv:
        v2.ZERO_FEATS = list(v2.OBJ_FEATS)
        print(f"four-channel predictor: object features {v2.OBJ_FEATS} zeroed "
              f"(gaze and head velocity only)")
    else:
        print("full 13-channel predictor (object geometry retained)")

    errs = policy_errors("--lopo" in argv)

    # Cache the per-frame errors so error_distribution.py does not have to repeat the
    # whole sweep -- the two analyses consume the same arrays. Ablated and full runs use
    # separate caches so neither can silently overwrite the other's results.
    if "--lopo" in argv:
        cache = os.path.join(HERE, "error_dist_lopo_4ch.npz" if "--ablate-objects" in argv
                             else "error_dist_lopo.npz")
        np.savez_compressed(cache, **{f"{ms}__{pol}": errs[ms][pol]
                                      for ms in errs for pol in errs[ms]})
        print(f"\ncached per-frame errors -> {cache}", flush=True)

    print("\n==== Split-render foveation: required high-quality region + bandwidth ====")
    print(f"(FOVEA={FOVEA} deg, TRACKER={TRACKER} deg; region area ~ R^2; predicted = v2 residual)")
    for ms in v2.HOR_MS:
        e = errs[ms]
        print(f"\n+{ms} ms latency  (n={len(e['predicted']):,})")
        for C in COVER:
            Rp, Rper, Rfix = (required_R(e[k], C) for k in ("predicted", "persistence", "fixed"))
            print(f"  {C}% coverage:  R_pred={Rp:5.1f}  R_persist={Rper:5.1f}  R_fixed={Rfix:5.1f} deg   "
                  f"bandwidth vs persist={100 * bandwidth_saving(Rper, Rp):+3.0f}%  "
                  f"vs fixed={100 * bandwidth_saving(Rfix, Rp):+3.0f}%", flush=True)


if __name__ == "__main__":
    main()

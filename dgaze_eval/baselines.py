#!/usr/bin/env python3
# Phase 4 baselines: future-gaze angular error at 100/150/300 ms on the P003
# pilot, with LEAVE-ONE-SESSION-OUT evaluation (numbers reflect generalization,
# not memorization). Establishes the bar that retrained DGaze must beat.
#
#   persistence : pred = gaze(t)            (parameter-free)
#   linear      : least-squares from [gaze, gaze-vel, head-vel, nearest obj]
#   head-forward: pred = (0,0)              (reference)
#   nearest obj : pred = obj1 angular pos   (reference)
#
#   python3 baselines.py "~/Desktop/headset_data/**/*P003*.csv"

import sys
import glob
import os
import math
import numpy as np

DT = 0.010
VEL_RANGE = 700.0
HORIZONS_MS = [100, 150, 300]

# HMD screen params (HTC Vive) -- identical to offline_eval / CalAngularDist.
VFOV = math.pi * 110.0 / 180.0
SCREEN_W, SCREEN_H = 1080.0, 1200.0
SCREEN_CX, SCREEN_CY = 0.5 * SCREEN_W, 0.5 * SCREEN_H
SCREEN_DIST = 0.5 * SCREEN_H / math.tan(VFOV / 2.0)


def angular_to_screen_px(ang):
    ang = np.asarray(ang, dtype=np.float64)
    a = np.clip(ang, -75.0, 75.0)
    px = SCREEN_CX + SCREEN_DIST * np.tan(np.deg2rad(a[..., 0]))
    py = SCREEN_CY + SCREEN_DIST * np.tan(np.deg2rad(a[..., 1]))
    return px, py


def angular_dist(gt, pr):
    gx, gy = angular_to_screen_px(gt)
    px, py = angular_to_screen_px(pr)
    e2g = np.sqrt(SCREEN_DIST**2 + (gx - SCREEN_CX)**2 + (gy - SCREEN_CY)**2)
    e2p = np.sqrt(SCREEN_DIST**2 + (px - SCREEN_CX)**2 + (py - SCREEN_CY)**2)
    g2p = np.sqrt((px - gx)**2 + (py - gy)**2)
    cosv = np.clip((e2g**2 + e2p**2 - g2p**2) / (2.0 * e2g * e2p), -1.0, 1.0)
    return np.degrees(np.arccos(cosv))


def qrot(qx, qy, qz, qw, vx, vy, vz):
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (vx + qw * tx + (qy * tz - qz * ty),
            vy + qw * ty + (qz * tx - qx * tz),
            vz + qw * tz + (qx * ty - qy * tx))


def head_vel(angle_rad):
    v = np.zeros_like(angle_rad)
    v[1:] = np.clip(np.sin(angle_rad[1:] - angle_rad[:-1]) * (180.0 / math.pi) / DT,
                    -VEL_RANGE, VEL_RANGE)
    return v


def prep(path):
    """Return per-session arrays on a uniform 10ms grid."""
    r = np.genfromtxt(path, delimiter=",", names=True, dtype=None,
                      encoding="utf-8", invalid_raise=False)

    def c(k):
        return r[k].astype(np.float64)
    t = c("t_ms")
    keep = np.isfinite(t) & np.isfinite(c("head_qw")) & np.isfinite(c("gaze_fwd_x"))
    t = (t[keep] - t[keep][0]) / 1000.0
    o = np.argsort(t, kind="stable")
    t = t[o]

    def s(a):
        return a[keep][o]
    grid = np.arange(t[0], t[-1], DT)

    def ip(k):
        return np.interp(grid, t, s(c(k)))
    qx, qy, qz, qw = ip("head_qx"), ip("head_qy"), ip("head_qz"), ip("head_qw")
    nrm = np.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
    nrm[nrm < 1e-9] = 1.0
    qx, qy, qz, qw = qx / nrm, qy / nrm, qz / nrm, qw / nrm

    fx = 2.0 * (qx * qz + qw * qy)
    fy = 2.0 * (qy * qz - qw * qx)
    fz = 1.0 - 2.0 * (qx * qx + qy * qy)
    hvx = head_vel(np.arctan2(fx, fz))
    hvy = head_vel(np.arctan2(fy, np.sqrt(fx**2 + fz**2)))

    glx, gly, glz = qrot(-qx, -qy, -qz, qw, ip("gaze_fwd_x"),
                         ip("gaze_fwd_y"), ip("gaze_fwd_z"))
    gx = np.degrees(np.arctan2(glx, glz))
    gy = np.degrees(np.arctan2(gly, glz))
    valid = (ip("gaze_valid") > 0.999) & (glz > 0.05) & np.isfinite(gx) & np.isfinite(gy)

    o1x, o1y, o1d = ip("obj1_angX"), ip("obj1_angY"), ip("obj1_dist")
    gvx = np.gradient(gx) / DT
    gvy = np.gradient(gy) / DT
    return dict(gx=gx, gy=gy, gvx=gvx, gvy=gvy, hvx=hvx, hvy=hvy,
                o1x=o1x, o1y=o1y, o1d=o1d, valid=valid, n=grid.shape[0])


def feats(d, idx):
    return np.column_stack([
        np.ones_like(idx, dtype=np.float64),
        d["gx"][idx], d["gy"][idx], d["gvx"][idx], d["gvy"][idx],
        d["hvx"][idx], d["hvy"][idx], d["o1x"][idx], d["o1y"][idx], d["o1d"][idx]])


def main():
    pats = sys.argv[1:] or ["~/Desktop/headset_data/dataset/*.csv"]
    files = []
    for p in pats:
        files += glob.glob(os.path.expanduser(p), recursive=True)
    files = sorted(set(files))
    sess = [prep(f) for f in files]
    print("=" * 78)
    print(f"Phase 4 baselines  ({len(sess)} sessions, leave-one-session-out)")
    print("=" * 78)

    for ms in HORIZONS_MS:
        h = ms // int(DT * 1000)
        # build per-session (cur idx, tgt gaze, features) honouring validity
        per = []
        for d in sess:
            cur = np.arange(0, d["n"] - h)
            tgt = cur + h
            m = d["valid"][cur] & d["valid"][tgt]
            cur, tgt = cur[m], tgt[m]
            per.append((d, cur, tgt))

        preds = {k: [] for k in ("persist", "linear", "headfwd", "obj1")}
        gts = []
        for i, (d, cur, tgt) in enumerate(per):
            gt = np.column_stack([d["gx"][tgt], d["gy"][tgt]])
            # leave-one-out linear: train on all other sessions
            Xtr, Ytr = [], []
            for j, (dj, cj, tj) in enumerate(per):
                if j == i:
                    continue
                Xtr.append(feats(dj, cj))
                Ytr.append(np.column_stack([dj["gx"][tj], dj["gy"][tj]]))
            Xtr, Ytr = np.vstack(Xtr), np.vstack(Ytr)
            W, *_ = np.linalg.lstsq(Xtr, Ytr, rcond=None)
            lin = np.clip(feats(d, cur) @ W, -70.0, 70.0)

            gts.append(gt)
            preds["persist"].append(np.column_stack([d["gx"][cur], d["gy"][cur]]))
            preds["linear"].append(lin)
            preds["headfwd"].append(np.zeros_like(gt))
            preds["obj1"].append(np.column_stack([d["o1x"][cur], d["o1y"][cur]]))

        gt = np.vstack(gts)
        print(f"\n+{ms} ms  (n={gt.shape[0]:,})")
        rows = [("persistence (gaze@t)", "persist"),
                ("linear (gaze+vel+head+obj)", "linear"),
                ("head-forward (0,0)", "headfwd"),
                ("nearest object", "obj1")]
        res = {}
        for nm, k in rows:
            e = angular_dist(gt, np.vstack(preds[k]))
            res[k] = e.mean()
            print(f"  {nm:<30} mean={e.mean():6.2f}  median={np.median(e):6.2f}"
                  f"  p90={np.percentile(e,90):6.2f}")
        gain = 100.0 * (res["persist"] - res["linear"]) / res["persist"]
        print(f"  -> linear vs persistence: {gain:+.1f}% mean-error change")
    print("\n" + "=" * 78)
    print("Bar for retrained DGaze: must beat the lower of persistence/linear at "
          "each horizon.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Offline validation of the pretrained DGaze models against a GazeDataLogger
# CSV captured on the VIVE Focus Vision. No headset / no live ZMQ needed.
#
# Evaluates TWO pretrained models on the same recording:
#   1. DGaze_HeadObject        -> real-time gaze (11 feat/timestep)
#   2. DGaze_ET_GazeHeadObject -> gaze +100 ms in the FUTURE (13 feat/timestep)
#
# Feature format reproduced exactly from the original Unity client + servers:
#   real-time (11): [headVelX, headVelY, o1_angX,o1_angY,o1_dist, o2.., o3..]
#   future    (13): [gaze_angX, gaze_angY, headVelX, headVelY, o1.., o2.., o3..]
#   50 timesteps, time-ASCENDING, flat timestep-major, fed RAW (no normalization).
#
# Head velocity is recomputed from the logged head quaternion using the
# original forward-vector longitude/latitude (Atan2) definition -- the CSV's
# Euler-based head_v* columns are ~5x inflated and pitch-inverted.

import sys
import os
import math
import argparse
import numpy as np

# ---- repo paths -------------------------------------------------------------
REPO = "/Users/rohanrony/Desktop/TCD/Research/DGaze-master"
SERVER_DIR = os.path.join(REPO, "DGaze_Unity_Example", "DGaze_Server")
CKPT_DIR = os.path.join(REPO, "DGaze", "checkpoint")
CKPT_RT = os.path.join(CKPT_DIR, "DGaze_HeadObject", "checkpoint_epoch_030.tar")
CKPT_FUT = os.path.join(CKPT_DIR, "DGaze_100_GazeHeadObject", "checkpoint_epoch_030.tar")
DEFAULT_CSV = os.path.expanduser(
    "~/Desktop/headset_data/gaze_data_20250526_145851_P001-roh.csv")

sys.path.insert(0, SERVER_DIR)

import torch  # noqa: E402
from models.DGazeModels import DGaze_HeadObject, DGaze_ET_GazeHeadObject  # noqa: E402

# ---- constants --------------------------------------------------------------
SEQ_LEN = 50
N_OUTPUT = 2
DROPOUT = 0.5
DT = 0.010
VEL_RANGE = 700.0
HORIZON_MS = 100
HORIZON_STEPS = HORIZON_MS // int(DT * 1000)   # 10 grid steps = 100 ms

# HMD screen params (HTC Vive), matching the repo's CalAngularDist.py.
VFOV = math.pi * 110.0 / 180.0
SCREEN_W, SCREEN_H = 1080.0, 1200.0
SCREEN_CX, SCREEN_CY = 0.5 * SCREEN_W, 0.5 * SCREEN_H
SCREEN_DIST = 0.5 * SCREEN_H / math.tan(VFOV / 2.0)


def angular_to_screen(ang_deg):
    ang = np.asarray(ang_deg, dtype=np.float64)
    sx = 0.5 + (SCREEN_DIST * np.tan(np.deg2rad(ang[..., 0]))) / SCREEN_W
    sy = 0.5 + (SCREEN_DIST * np.tan(np.deg2rad(ang[..., 1]))) / SCREEN_H
    return np.stack([sx, sy], axis=-1)


def angular_dist(gth_ang, prd_ang):
    """Visual-angle error (deg). Vectorized reproduction of CalAngularDist."""
    g = angular_to_screen(gth_ang)
    p = angular_to_screen(prd_ang)
    gx, gy = g[..., 0] * SCREEN_W, g[..., 1] * SCREEN_H
    px, py = p[..., 0] * SCREEN_W, p[..., 1] * SCREEN_H
    e2g = np.sqrt(SCREEN_DIST**2 + (gx - SCREEN_CX)**2 + (gy - SCREEN_CY)**2)
    e2p = np.sqrt(SCREEN_DIST**2 + (px - SCREEN_CX)**2 + (py - SCREEN_CY)**2)
    g2p = np.sqrt((px - gx)**2 + (py - gy)**2)
    cosv = np.clip((e2g**2 + e2p**2 - g2p**2) / (2.0 * e2g * e2p), -1.0, 1.0)
    return np.degrees(np.arccos(cosv))


def qrot(qx, qy, qz, qw, vx, vy, vz):
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    rx = vx + qw * tx + (qy * tz - qz * ty)
    ry = vy + qw * ty + (qz * tx - qx * tz)
    rz = vz + qw * tz + (qx * ty - qy * tx)
    return rx, ry, rz


def head_velocity(angle_rad):
    v = np.zeros_like(angle_rad)
    v[1:] = np.clip(np.sin(angle_rad[1:] - angle_rad[:-1]) * (180.0 / math.pi) / DT,
                    -VEL_RANGE, VEL_RANGE)
    return v


def load_model(ModelClass, seq_feat, ckpt_path):
    model = ModelClass(SEQ_LEN, seq_feat, N_OUTPUT, DROPOUT)
    model = torch.nn.DataParallel(model)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--gaze_yaw_correct", default="0",
                    help="'auto', or world-Y degrees, to fix pre-rig-fix gaze")
    args = ap.parse_args()

    print("=" * 72)
    print("DGaze offline validation  (real-time + future-100ms)")
    print("CSV:", args.csv)
    print("=" * 72)

    rows = np.genfromtxt(args.csv, delimiter=",", names=True,
                         dtype=None, encoding="utf-8", invalid_raise=False)
    print(f"\nLoaded {rows.shape[0]} raw rows, {len(rows.dtype.names)} columns")

    def col(name):
        return rows[name].astype(np.float64)

    t_ms = col("t_ms")
    qx, qy, qz, qw = col("head_qx"), col("head_qy"), col("head_qz"), col("head_qw")
    valid = col("gaze_valid")
    gfx, gfy, gfz = col("gaze_fwd_x"), col("gaze_fwd_y"), col("gaze_fwd_z")
    csv_vyaw, csv_vpitch = col("head_vyaw_dps"), col("head_vpitch_dps")
    obj = {k: col(f"obj{k}_angX") for k in (1, 2, 3)}
    objy = {k: col(f"obj{k}_angY") for k in (1, 2, 3)}
    objd = {k: col(f"obj{k}_dist") for k in (1, 2, 3)}

    finite = np.isfinite(t_ms) & np.isfinite(qx) & np.isfinite(qw)
    keep = finite
    t_s = (t_ms[keep] - t_ms[keep][0]) / 1000.0
    order = (np.argsort(t_s, kind="stable") if np.any(np.diff(t_s) <= 0)
             else np.arange(t_s.shape[0]))
    t_s = t_s[order]

    def sel(a):
        return a[keep][order]

    qx, qy, qz, qw = sel(qx), sel(qy), sel(qz), sel(qw)
    valid = sel(valid)
    gfx, gfy, gfz = sel(gfx), sel(gfy), sel(gfz)
    csv_vyaw, csv_vpitch = sel(csv_vyaw), sel(csv_vpitch)
    for k in (1, 2, 3):
        obj[k], objy[k], objd[k] = sel(obj[k]), sel(objy[k]), sel(objd[k])

    dur = t_s[-1] - t_s[0]
    print(f"Usable rows: {t_s.shape[0]}, duration: {dur:.1f}s, "
          f"mean dt: {1000*dur/(t_s.shape[0]-1):.2f}ms, "
          f"gaze_valid rate: {100*valid.mean():.1f}%")

    # ---- resample to uniform 10ms grid --------------------------------------
    grid = np.arange(t_s[0], t_s[-1], DT)
    N = grid.shape[0]

    def ip(c):
        return np.interp(grid, t_s, c)

    gqx, gqy, gqz, gqw = ip(qx), ip(qy), ip(qz), ip(qw)
    nrm = np.sqrt(gqx**2 + gqy**2 + gqz**2 + gqw**2)
    nrm[nrm < 1e-9] = 1.0
    gqx, gqy, gqz, gqw = gqx / nrm, gqy / nrm, gqz / nrm, gqw / nrm

    fx = 2.0 * (gqx * gqz + gqw * gqy)
    fy = 2.0 * (gqy * gqz - gqw * gqx)
    fz = 1.0 - 2.0 * (gqx * gqx + gqy * gqy)
    lon = np.arctan2(fx, fz)
    lat = np.arctan2(fy, np.sqrt(fx**2 + fz**2))
    headVelX = head_velocity(lon)
    headVelY = head_velocity(lat)

    yaw_corr = np.corrcoef(headVelX, ip(csv_vyaw))[0, 1]
    pitch_corr = np.corrcoef(headVelY, ip(csv_vpitch))[0, 1]
    print("\nHead-velocity check (recomputed-from-quaternion vs CSV columns):")
    print(f"  recomputed yaw std={headVelX.std():6.2f}  CSV yaw std={ip(csv_vyaw).std():7.2f}  corr={yaw_corr:+.2f}")
    print(f"  recomputed pitch std={headVelY.std():6.2f}  CSV pitch std={ip(csv_vpitch).std():7.2f}  corr={pitch_corr:+.2f}")
    yaw_ratio = ip(csv_vyaw).std() / max(headVelX.std(), 1e-6)
    if pitch_corr < 0.0 or yaw_ratio > 3.0:
        print("  -> CSV head_v* are inflated/sign-flipped (pre-fix Euler logger); using recomputed.")
    else:
        print("  -> CSV head_v* consistent with quaternion (logger fix active); "
              "using recomputed for grid alignment.")

    o = {f"{k}x": ip(obj[k]) for k in (1, 2, 3)}
    o.update({f"{k}y": ip(objy[k]) for k in (1, 2, 3)})
    o.update({f"{k}d": ip(objd[k]) for k in (1, 2, 3)})
    obj_feats = [o["1x"], o["1y"], o["1d"], o["2x"], o["2y"], o["2d"],
                 o["3x"], o["3y"], o["3d"]]

    # Optional world-Y correction for recordings made BEFORE the logger rig-frame
    # fix. Such CSVs stored gaze in XR tracking space while head was world space,
    # so a yawed rig leaks its rotation into the gaze. "auto" finds the world-Y
    # angle that minimises mean |head-local yaw| over valid frames (the true gaze
    # is centred on the head on average); a number applies that fixed correction.
    rgfx, rgfy, rgfz = ip(gfx), ip(gfy), ip(gfz)
    vmask = ip(valid) > 0.999
    if args.gaze_yaw_correct == "auto":
        best_t, best_c = 0.0, 1e18
        for th in np.arange(-180.0, 180.0, 1.0):
            c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
            cx, cz = c * rgfx + s * rgfz, -s * rgfx + c * rgfz
            lx, _, lz = qrot(-gqx, -gqy, -gqz, gqw, cx, rgfy, cz)
            cost = np.nanmean(np.abs(np.degrees(np.arctan2(lx, lz)))[vmask])
            if cost < best_c:
                best_c, best_t = cost, th
        theta = best_t
        print(f"\n[gaze_yaw_correct=auto] estimated world-Y gaze correction = "
              f"{theta:+.0f} deg  (mean|head-local yaw| -> {best_c:.1f} deg)")
    else:
        theta = float(args.gaze_yaw_correct)
    if theta != 0.0:
        c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
        rgfx, rgfz = c * rgfx + s * rgfz, -s * rgfx + c * rgfz

    # ground-truth gaze: head-local, screen-projection angular coords
    glx, gly, glz = qrot(-gqx, -gqy, -gqz, gqw, rgfx, rgfy, rgfz)
    gt_angX = np.degrees(np.arctan2(glx, glz))
    gt_angY = np.degrees(np.arctan2(gly, glz))
    gvalid = ip(valid) > 0.999
    gfwd_ok = glz > 0.05

    # ---- evaluation helper ---------------------------------------------------
    def evaluate(label, ModelClass, ckpt, feat_arrays, horizon, persistence):
        seq_feat = len(feat_arrays)
        feat = np.stack(feat_arrays, axis=1).astype(np.float32)        # (N, F)
        W = SEQ_LEN
        M = N - W + 1 - horizon
        win_idx = np.arange(M)[:, None] + np.arange(W)[None, :]
        X = feat[win_idx].reshape(M, W * seq_feat)
        cur = np.arange(W - 1, W - 1 + M)
        tgt = cur + horizon

        gt_t = np.stack([gt_angX[tgt], gt_angY[tgt]], axis=1)
        mask = (gvalid[tgt] & gfwd_ok[tgt] & gvalid[cur] & gfwd_ok[cur]
                & np.isfinite(gt_t[:, 0]) & np.isfinite(gt_t[:, 1]))
        K = int(mask.sum())

        model = load_model(ModelClass, seq_feat, ckpt)
        with torch.no_grad():
            pred = model(torch.from_numpy(X[mask])).numpy()
        gt_m = gt_t[mask]

        err = angular_dist(gt_m, pred)
        err_center = angular_dist(gt_m, np.zeros_like(gt_m))
        o1_ang = np.stack([o["1x"][cur][mask], o["1y"][cur][mask]], axis=1)
        err_obj1 = angular_dist(gt_m, o1_ang)
        rows_out = [("DGaze model", err),
                    ("baseline: head-forward", err_center),
                    ("baseline: nearest object", err_obj1)]
        if persistence:
            persist = np.stack([gt_angX[cur][mask], gt_angY[cur][mask]], axis=1)
            err_persist = angular_dist(gt_m, persist)
            rows_out.insert(1, ("baseline: persistence (gaze@t)", err_persist))

        print("\n" + "=" * 72)
        print(f"{label}   ({K} valid windows, {seq_feat} feat/timestep)")
        print("=" * 72)
        for nm, e in rows_out:
            print(f"  {nm:<32} mean={e.mean():6.2f}  median={np.median(e):6.2f}"
                  f"  p90={np.percentile(e,90):6.2f}")

        ref = err_persist if persistence else err_center
        ref_nm = "persistence" if persistence else "head-forward"
        gain = 100.0 * (ref.mean() - err.mean()) / ref.mean()
        print(f"  -> DGaze vs {ref_nm}: {gain:+.1f}% mean-error change")

        # conditioning breakdown
        speed = np.sqrt(headVelX[cur][mask]**2 + headVelY[cur][mask]**2)
        present = o["1d"][cur][mask] != 0.0
        moving = speed > 20.0
        print(f"  context: object-present {100*present.mean():.0f}%, "
              f"head-moving {100*moving.mean():.0f}%")
        for nm, m in [("object present + head moving", present & moving),
                      ("head ~still (eye-only)", ~moving)]:
            if m.sum() >= 20:
                print(f"    {nm:<30} n={int(m.sum()):>6}  "
                      f"DGaze={err[m].mean():6.2f}  {ref_nm}={ref[m].mean():6.2f}")
        return err

    evaluate("REAL-TIME gaze: DGaze_HeadObject", DGaze_HeadObject, CKPT_RT,
             [headVelX, headVelY] + obj_feats, horizon=0, persistence=False)

    evaluate(f"FUTURE +{HORIZON_MS}ms gaze: DGaze_ET_GazeHeadObject",
             DGaze_ET_GazeHeadObject, CKPT_FUT,
             [gt_angX, gt_angY, headVelX, headVelY] + obj_feats,
             horizon=HORIZON_STEPS, persistence=True)

    print("\n" + "=" * 72)


if __name__ == "__main__":
    main()

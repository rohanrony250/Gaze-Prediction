#!/usr/bin/env python3
# demo_foveation.py
# Phase 6 demo: replay a captured session as a foveated split-render preview. For each frame the sharp
# high-quality region is placed at the PREDICTED gaze; the periphery is blurred/downsampled (the
# bandwidth we'd save). Overlays: yellow = current gaze (one latency ago), red = predicted gaze (the
# region centre), green = actual gaze (now). You watch the region track the eyes, one render-latency ahead.
#
# Honesty: footage = your captured eye-camera frames; gaze = real eye-tracker; prediction = a held-out
# linear gaze model (the project's fast baseline, ~= v2). Foveation is SIMULATED by blurring the
# periphery of the captured frame - it visualises the policy, it is not a live renderer. gaze->pixel
# uses an assumed eye-camera FOV (--fov), so marker placement is approximate.
#
#   python3 demo_foveation.py                                             # default P0026, +300 ms -> mp4
#   python3 demo_foveation.py --session P0026 --latency 300 --fov 90 --radius 15 --fps 10 --maxframes 400

import sys, os, glob
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import retrain_dgaze_v2 as v2
import build_saliency as bs

HEADSET = os.path.expanduser("~/Desktop/headset_data")


def opt(a, k, d):
    return a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else d


def windows_t(d, h):
    """curg, futg, lin, future_time_ms for each valid window (v2.windows + the window's future time)."""
    N, W = d["n"], v2.SEQ; M = N - W + 1 - h
    cur = np.arange(W - 1, W - 1 + M); tgt = cur + h
    curg, futg = d["F"][cur, 0:2], d["F"][tgt, 0:2]
    lin = np.column_stack([d["F"][cur, 0], d["F"][cur, 1], d["gvx"][cur], d["gvy"][cur],
                           d["F"][cur, 2], d["F"][cur, 3], d["F"][cur, 4], d["F"][cur, 5], d["F"][cur, 6]])
    m = d["valid"][cur] & d["valid"][tgt] & np.isfinite(futg).all(1) & np.isfinite(curg).all(1)
    ftime_ms = d["t"][tgt] * 1000.0 + d["t0"]
    return curg[m], futg[m], lin[m], ftime_ms[m]


def fit_linear(train_csvs, h):
    """Ridge on the residual (futg-curg) over held-out participants -> predict(lin) = residual."""
    Ls, Rs = [], []
    for c in train_csvs:
        cg, fg, lin, _ = windows_t(v2.prep(c), h)
        Ls.append(lin); Rs.append(fg - cg)
    L, R = np.vstack(Ls), np.vstack(Rs)
    m, s = L.mean(0), L.std(0); s[s < 1e-6] = 1
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):   # spurious macOS BLAS FP flags
        Xb = np.hstack([np.ones((len(L), 1)), (L - m) / s])
        A = Xb.T @ Xb + np.eye(Xb.shape[1]); A[0, 0] -= 1.0               # ridge, bias unregularised
        Wl = np.linalg.solve(A, Xb.T @ R)

    def predict(lin):
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return np.hstack([np.ones((len(lin), 1)), (lin - m) / s]) @ Wl
    return predict


def gaze_to_px(g, size, fov):
    """gaze (deg, [...,2]) -> pixel in a size x size frame with full FOV `fov` (perspective)."""
    g = np.clip(g, -fov / 2 + 1, fov / 2 - 1)
    f = (size / 2) / np.tan(np.radians(fov / 2))
    px = size / 2 + f * np.tan(np.radians(g[..., 0]))
    py = size / 2 - f * np.tan(np.radians(g[..., 1]))             # image y is down; pitch up -> smaller y
    return np.stack([px, py], -1)


def main():
    a = sys.argv[1:]
    sid = opt(a, "--session", "P0026")
    lat = int(opt(a, "--latency", 300)); h = lat // int(v2.DT * 1000)
    fov = float(opt(a, "--fov", 90)); Rdeg = float(opt(a, "--radius", 15))
    fps = int(opt(a, "--fps", 10)); maxf = int(opt(a, "--maxframes", 400)); disp = int(opt(a, "--size", 768))
    out = opt(a, "--out", os.path.join(HERE, f"demo_foveation_{sid}_{lat}ms.mp4"))

    csv = glob.glob(f"{HEADSET}/dataset/*_{sid}.csv")[0]
    frames = bs.list_frames(glob.glob(f"{HEADSET}/*_{sid}_frames")[0])
    cg, fg, lin, ftime = windows_t(v2.prep(csv), h)
    print(f"{sid}: {len(frames)} frames, {len(cg)} windows; fitting held-out predictor...", flush=True)
    train = [c for c in sorted(glob.glob(f"{HEADSET}/dataset/*.csv"))
             if not os.path.exists(f"{HEADSET}/saliency_" + os.path.basename(c).replace('.csv', '') + ".npz")]
    pred = cg + fit_linear(train, h)(lin)                          # predicted gaze at each window's future time

    P_cur, P_pred, P_act = (gaze_to_px(x, disp, fov) for x in (cg, pred, fg))
    Rpx = (disp / 2) / np.tan(np.radians(fov / 2)) * np.tan(np.radians(Rdeg))
    r_in, r_out = Rpx, Rpx * 2.0                                   # wide, soft sharp->blur falloff band
    yy, xx = np.mgrid[0:disp, 0:disp].astype(np.float32)
    sc = disp / 512.0                                             # scale overlays with resolution
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (disp, disp))
    n = 0
    for t_ms, path in frames:
        if maxf and n >= maxf:            # --maxframes 0 = all frames (whole session)
            break
        wi = int(np.argmin(np.abs(ftime - t_ms)))
        if abs(ftime[wi] - t_ms) > 200:                           # no window lands near this frame
            continue
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.resize(img, (disp, disp), interpolation=cv2.INTER_LANCZOS4)             # crisp upscale
        img = cv2.addWeighted(img, 1.6, cv2.GaussianBlur(img, (0, 0), 1.5 * sc), -0.6, 0)  # unsharp -> crisper fovea
        sm = max(8, int(disp // 14))
        blur = cv2.GaussianBlur(cv2.resize(cv2.resize(img, (sm, sm)), (disp, disp)), (0, 0), 3 * sc)  # low-res, de-blocked
        cx, cy = P_pred[wi]
        t = np.clip((np.hypot(xx - cx, yy - cy) - r_in) / (r_out - r_in), 0, 1)
        mask = (1 - t * t * (3 - 2 * t))[..., None]               # smoothstep -> soft transition, no hard ring
        frame = (img * mask + blur * (1 - mask)).astype(np.uint8)
        for pt, col in ((P_cur[wi], (0, 220, 255)), (P_pred[wi], (0, 0, 255)), (P_act[wi], (0, 220, 0))):
            cv2.circle(frame, tuple(np.int32(pt)), max(4, int(6 * sc)), col, -1, cv2.LINE_AA)
        err = float(np.hypot(*(pred[wi] - fg[wi])))
        cv2.putText(frame, f"latency {lat}ms   pred err {err:.1f} deg", (int(10 * sc), int(28 * sc)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62 * sc, (255, 255, 255), max(1, int(2 * sc)), cv2.LINE_AA)
        cv2.putText(frame, "yellow=now-latency   red=predicted (sharp)   green=tracked gaze (gt)",
                    (int(10 * sc), disp - int(16 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 0.42 * sc,
                    (255, 255, 255), max(1, int(1.5 * sc)), cv2.LINE_AA)
        vw.write(frame); n += 1
    vw.release()
    print(f"wrote {n} frames -> {out}", flush=True)


if __name__ == "__main__":
    main()

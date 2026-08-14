#!/usr/bin/env python3
# Phase 4b: retrain DGaze (DGaze_ET_GazeHeadObject, 13 feat) on the P003 pilot
# and compare to the 4a baselines on the SAME held-out session.
#
# Faithful to the authors' recipe: L1 loss, Adam lr=1e-2, step-decay x0.1 at
# epochs [5,10,15,20,25,30], 30 epochs, batch 64, dropout 0.5, weight_init.
# Future gaze predicted at 100/150/300 ms. One session held out as test; the
# other 5 train. Persistence + linear recomputed on the identical test set.
#
#   python3 retrain_dgaze.py "~/Desktop/headset_data/**/*P003*.csv"

import sys
import os
import glob
import math
import numpy as np

DGAZE = "/Users/rohanrony/Desktop/TCD/Research/DGaze-master/DGaze"
sys.path.insert(0, DGAZE)

import torch
import torch.nn as nn
from models.DGazeModels import DGaze_ET_GazeHeadObject
from models import weight_init

torch.manual_seed(0)
np.random.seed(0)
DEV = torch.device("mps" if torch.backends.mps.is_available()
                   else ("cuda" if torch.cuda.is_available() else "cpu"))

DT = 0.010
SEQ = 50
VEL = 700.0
HORIZONS_MS = [100, 150, 300]
EPOCHS, BATCH, LR, SCHED, GAMMA = 30, 64, 1e-2, {5, 10, 15, 20, 25, 30}, 0.1

VFOV = math.pi * 110.0 / 180.0
SW, SH = 1080.0, 1200.0
CX, CY = 0.5 * SW, 0.5 * SH
SD = 0.5 * SH / math.tan(VFOV / 2.0)


def ang_dist(gt, pr):
    def px(a):
        a = np.clip(np.asarray(a, float), -75, 75)
        return CX + SD * np.tan(np.deg2rad(a[..., 0])), CY + SD * np.tan(np.deg2rad(a[..., 1]))
    gx, gy = px(gt)
    pxx, pyy = px(pr)
    e2g = np.sqrt(SD**2 + (gx - CX)**2 + (gy - CY)**2)
    e2p = np.sqrt(SD**2 + (pxx - CX)**2 + (pyy - CY)**2)
    g2p = np.sqrt((pxx - gx)**2 + (pyy - gy)**2)
    return np.degrees(np.arccos(np.clip((e2g**2 + e2p**2 - g2p**2) / (2 * e2g * e2p), -1, 1)))


def qrot(qx, qy, qz, qw, vx, vy, vz):
    tx = 2 * (qy * vz - qz * vy); ty = 2 * (qz * vx - qx * vz); tz = 2 * (qx * vy - qy * vx)
    return (vx + qw * tx + qy * tz - qz * ty,
            vy + qw * ty + qz * tx - qx * tz,
            vz + qw * tz + qx * ty - qy * tx)


def head_vel(a):
    v = np.zeros_like(a)
    v[1:] = np.clip(np.sin(a[1:] - a[:-1]) * (180.0 / math.pi) / DT, -VEL, VEL)
    return v


def prep(path):
    r = np.genfromtxt(path, delimiter=",", names=True, dtype=None,
                      encoding="utf-8", invalid_raise=False)

    def c(k):
        return r[k].astype(np.float64)
    t = c("t_ms")
    keep = np.isfinite(t) & np.isfinite(c("head_qw")) & np.isfinite(c("gaze_fwd_x"))
    t = (t[keep] - t[keep][0]) / 1000.0
    o = np.argsort(t, kind="stable"); t = t[o]

    def s(a):
        return a[keep][o]
    grid = np.arange(t[0], t[-1], DT)

    def ip(k):
        return np.interp(grid, t, s(c(k)))
    qx, qy, qz, qw = ip("head_qx"), ip("head_qy"), ip("head_qz"), ip("head_qw")
    nrm = np.sqrt(qx**2 + qy**2 + qz**2 + qw**2); nrm[nrm < 1e-9] = 1
    qx, qy, qz, qw = qx / nrm, qy / nrm, qz / nrm, qw / nrm
    fx = 2 * (qx * qz + qw * qy); fy = 2 * (qy * qz - qw * qx); fz = 1 - 2 * (qx * qx + qy * qy)
    hvx = head_vel(np.arctan2(fx, fz)); hvy = head_vel(np.arctan2(fy, np.sqrt(fx**2 + fz**2)))
    glx, gly, glz = qrot(-qx, -qy, -qz, qw, ip("gaze_fwd_x"), ip("gaze_fwd_y"), ip("gaze_fwd_z"))
    gx = np.degrees(np.arctan2(glx, glz)); gy = np.degrees(np.arctan2(gly, glz))
    valid = (ip("gaze_valid") > 0.999) & (glz > 0.05) & np.isfinite(gx) & np.isfinite(gy)
    # 13-feature matrix, DGaze_ET order: gaze, headvel, o1, o2, o3
    F = np.column_stack([gx, gy, hvx, hvy,
                         ip("obj1_angX"), ip("obj1_angY"), ip("obj1_dist"),
                         ip("obj2_angX"), ip("obj2_angY"), ip("obj2_dist"),
                         ip("obj3_angX"), ip("obj3_angY"), ip("obj3_dist")]).astype(np.float32)
    return dict(F=F, gvx=np.gradient(gx) / DT, gvy=np.gradient(gy) / DT,
                valid=valid, n=grid.shape[0])


def windows(d, h):
    N, W = d["n"], SEQ
    M = N - W + 1 - h
    wi = np.arange(M)[:, None] + np.arange(W)[None, :]
    X = d["F"][wi].reshape(M, W * 13)
    cur = np.arange(W - 1, W - 1 + M); tgt = cur + h
    Y = d["F"][tgt, 0:2]
    m = d["valid"][cur] & d["valid"][tgt] & np.isfinite(Y).all(1)
    lin = np.column_stack([np.ones(M), d["F"][cur, 0], d["F"][cur, 1], d["gvx"][cur],
                           d["gvy"][cur], d["F"][cur, 2], d["F"][cur, 3],
                           d["F"][cur, 4], d["F"][cur, 5], d["F"][cur, 6]])
    return X[m], Y[m], d["F"][cur][m, 0:2], lin[m]   # X, Y, persistence, linear-feats


def predict(model, X):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            xb = torch.from_numpy(X[i:i + 4096]).float().to(DEV)
            out.append(model(xb).cpu().numpy())
    return np.vstack(out)


def train_eval(train_d, val_d, test_d, h):
    Xtr, Ytr, Ltr_x, Ltr_y = [], [], [], []
    for d in train_d:
        X, Y, _, lin = windows(d, h)
        Xtr.append(X); Ytr.append(Y); Ltr_x.append(lin); Ltr_y.append(Y)
    Xtr, Ytr = np.vstack(Xtr), np.vstack(Ytr)
    Ltr_x, Ltr_y = np.vstack(Ltr_x), np.vstack(Ltr_y)
    Xva, Yva, _, _ = windows(val_d, h)            # validation = a held-out TRAIN session
    Xte, Yte, persist, Lte = windows(test_d, h)   # test = the final held-out session

    # ---- linear baseline (lstsq on the same train sessions DGaze sees) ----
    # errstate: macOS Accelerate BLAS raises spurious divide/overflow/invalid FP
    # flags on clean inputs (verified bit-identical to einsum); the assert below
    # still catches any real numerical failure.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        Wlin, *_ = np.linalg.lstsq(Ltr_x, Ltr_y, rcond=None)
        lin_pred = np.clip(Lte @ Wlin, -70, 70)
    assert np.isfinite(lin_pred).all(), "linear baseline produced non-finite predictions"

    # ---- DGaze retrain: per-epoch train/val error + best-val (early-stopping) ----
    model = DGaze_ET_GazeHeadObject(SEQ, 13, 2, 0.5).to(DEV)
    model.apply(weight_init)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.L1Loss()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(Xtr).float(),
                                        torch.from_numpy(Ytr).float())
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True)
    sub = np.random.RandomState(0).choice(len(Xtr), min(8000, len(Xtr)), replace=False)

    lr = LR
    best = {"val": 1e18, "ep": 0, "train": 0.0, "state": None}
    for ep in range(EPOCHS):
        if (ep + 1) in SCHED:
            lr *= GAMMA
            for g in opt.param_groups:
                g["lr"] = lr
        model.train()
        run_loss, seen = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(DEV), yb.to(DEV)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward(); opt.step()
            run_loss += loss.item() * xb.size(0); seen += xb.size(0)
        tr_err = ang_dist(Ytr[sub], predict(model, Xtr[sub])).mean()  # train angular err
        va_err = ang_dist(Yva, predict(model, Xva)).mean()            # val angular err
        if va_err < best["val"]:
            best = {"val": va_err, "ep": ep + 1, "train": tr_err,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}}
        print(f"    epoch {ep + 1:2d}/{EPOCHS}  lr={lr:.0e}  trainL1={run_loss/seen:5.2f}  "
              f"train_err={tr_err:5.2f}  val_err={va_err:5.2f}  gap={va_err - tr_err:+5.2f}",
              flush=True)

    model.load_state_dict(best["state"])    # keep the best-val model, not the last epoch
    pred = predict(model, Xte)
    return {
        "n": Yte.shape[0],
        "DGaze (retrained)": ang_dist(Yte, pred),
        "linear": ang_dist(Yte, lin_pred),
        "persistence": ang_dist(Yte, persist),
        "best_ep": best["ep"], "val": best["val"], "train": best["train"],
    }


def main():
    pats = sys.argv[1:] or ["~/Desktop/headset_data/dataset/*.csv"]
    files = []
    for p in pats:
        files += glob.glob(os.path.expanduser(p), recursive=True)
    files = sorted(set(files))
    sess = [prep(f) for f in files]
    order_n = list(np.argsort([d["n"] for d in sess])[::-1])
    test_i, val_i = int(order_n[0]), int(order_n[1])   # largest=test, 2nd largest=val
    train_d = [d for i, d in enumerate(sess) if i not in (test_i, val_i)]
    print("=" * 80)
    print(f"Phase 4b: retrain DGaze_ET_GazeHeadObject  (device={DEV})")
    print(f"{len(sess)} sessions | train on {len(train_d)} | "
          f"val=#{val_i} ({os.path.basename(files[val_i])[15:19]}, {sess[val_i]['n']}) | "
          f"test=#{test_i} ({os.path.basename(files[test_i])[15:19]}, {sess[test_i]['n']})")
    print("=" * 80)
    for ms in HORIZONS_MS:
        h = ms // int(DT * 1000)
        print(f"\n--- training +{ms} ms model ({EPOCHS} epochs) ---", flush=True)
        r = train_eval(train_d, sess[val_i], sess[test_i], h)
        print(f"\n+{ms} ms  (test n={r['n']:,})  [best val @ epoch {r['best_ep']}]")
        for k in ["DGaze (retrained)", "linear", "persistence"]:
            e = r[k]
            print(f"  {k:<22} mean={e.mean():6.2f}  median={np.median(e):6.2f}  p90={np.percentile(e,90):6.2f}")
        dg, li, pe = r["DGaze (retrained)"].mean(), r["linear"].mean(), r["persistence"].mean()
        bar = min(li, pe); tag = "linear" if li <= pe else "persistence"
        print(f"  overfit check: train_err={r['train']:.2f}  val_err={r['val']:.2f}  "
              f"test_err={dg:.2f}   (train->val gap {r['val'] - r['train']:+.2f} deg)")
        print(f"  -> DGaze vs {tag} (the bar): {100 * (bar - dg) / bar:+.1f}% mean-error change")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()

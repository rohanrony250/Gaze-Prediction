#!/usr/bin/env python3
# Phase 5 (context-aware): the v2 residual model PLUS optional scene-context
# features (--ior / --motion), to test whether they beat the v2 LOPO baseline.
# The three v2 fixes carry over:
#   1. RESIDUAL target    - predict (future - current) gaze, then add current gaze
#                           back. The net only learns the small drift; its floor is
#                           ~persistence (output 0 -> equals persistence).
#   2. GENTLER training    - lr 1e-3 with cosine decay over 50 epochs (not x0.1 every
#                           5), small weight decay, best-val early stopping.
#   3. STANDARDISED inputs - z-score each of the 13 features (train statistics only).
# Linear baseline is ridge on standardised features (also predicting the residual),
# which fixes v1's numerical blow-ups. Persistence is parameter-free.
#
# SPLIT is participant-level: whole participants are held out for val/test (a
# participant is never split across train and test), keyed off the trailing ID in
# the filename (P003-roh / P003_r collapse to P003). Default holdout = the two
# participants owning the largest single sessions. Flags:
#
#   python3 retrain_dgaze_v3_context.py                       # base (= v2, 13 feats) sanity check
#   python3 retrain_dgaze_v3_context.py --ior                 # + fixation-history / IOR features
#   python3 retrain_dgaze_v3_context.py --motion              # + per-object motion-onset features
#   python3 retrain_dgaze_v3_context.py --ior --motion --lopo # both, cross-validated (the result)
# Context features are APPENDED after the base 13 (so baselines/indices stay unchanged):
#   --ior    = decayed gaze centroid (2) + gaze speed (1)             [helps every frame]
#   --motion = per-object angular velocity (2) + onset pulse (1) x3   [helps object frames]
# Also accepts --test P / --val P, --epochs N (50), --batch N (1024). Object identity is
# deferred (generality cost) - see plan Phase 5.

import sys, os, glob, math, re
from collections import OrderedDict
import numpy as np

DGAZE = "/Users/rohanrony/Desktop/TCD/Research/DGaze-master/DGaze"
sys.path.insert(0, DGAZE)
import torch
import torch.nn as nn
from models.DGazeModels import DGaze_ET_GazeHeadObject
from models import weight_init

torch.manual_seed(0); np.random.seed(0)
DEV = torch.device("mps" if torch.backends.mps.is_available()
                   else ("cuda" if torch.cuda.is_available() else "cpu"))

DT = 0.010; SEQ = 50; NF = 13; VEL = 700.0
USE_IOR = False; USE_MOTION = False; IOR_TAU = 0.5   # context-feature flags (set by CLI); NF recomputed in main()
HOR_MS = [100, 150, 300]
EPOCHS, BATCH, LR, LR_MIN, WD = 50, 1024, 1e-3, 1e-5, 1e-4   # batch 1024: far fewer MPS dispatches

VFOV = math.pi*110/180; SW, SH = 1080., 1200.; CX, CY = 0.5*SW, 0.5*SH
SD = 0.5*SH/math.tan(VFOV/2)


def ang_dist(gt, pr):
    def px(a):
        a = np.clip(np.asarray(a, float), -75, 75)
        return CX + SD*np.tan(np.deg2rad(a[..., 0])), CY + SD*np.tan(np.deg2rad(a[..., 1]))
    gx, gy = px(gt); pxx, pyy = px(pr)
    e2g = np.sqrt(SD**2+(gx-CX)**2+(gy-CY)**2); e2p = np.sqrt(SD**2+(pxx-CX)**2+(pyy-CY)**2)
    g2p = np.sqrt((pxx-gx)**2+(pyy-gy)**2)
    return np.degrees(np.arccos(np.clip((e2g**2+e2p**2-g2p**2)/(2*e2g*e2p), -1, 1)))


def qrot(qx, qy, qz, qw, vx, vy, vz):
    tx = 2*(qy*vz-qz*vy); ty = 2*(qz*vx-qx*vz); tz = 2*(qx*vy-qy*vx)
    return vx+qw*tx+qy*tz-qz*ty, vy+qw*ty+qz*tx-qx*tz, vz+qw*tz+qx*ty-qy*tx


def head_vel(a):
    v = np.zeros_like(a); v[1:] = np.clip(np.sin(a[1:]-a[:-1])*(180/math.pi)/DT, -VEL, VEL); return v


def ewma(x, a):                                    # exp-weighted moving average -> recent-gaze anchor (IOR)
    y = np.empty_like(x); acc = float(x[0]) if len(x) else 0.0
    for i in range(len(x)):
        acc = a*x[i] + (1.0-a)*acc; y[i] = acc
    return y


def obj_vel(a, dist):                              # masked backward difference (deg/s); 0 when the object is absent
    present = dist != 0.0
    v = np.zeros_like(a)
    v[1:] = np.where(present[1:] & present[:-1], (a[1:]-a[:-1])/DT, 0.0)
    return v


def prep(path):
    r = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8", invalid_raise=False)
    def c(k): return r[k].astype(np.float64)
    t = c("t_ms")
    keep = np.isfinite(t) & np.isfinite(c("head_qw")) & np.isfinite(c("gaze_fwd_x"))
    t = (t[keep]-t[keep][0])/1000.0; o = np.argsort(t, kind="stable"); t = t[o]
    def s(a): return a[keep][o]
    grid = np.arange(t[0], t[-1], DT)
    def ip(k): return np.interp(grid, t, s(c(k)))
    qx, qy, qz, qw = ip("head_qx"), ip("head_qy"), ip("head_qz"), ip("head_qw")
    nrm = np.sqrt(qx**2+qy**2+qz**2+qw**2); nrm[nrm < 1e-9] = 1
    qx, qy, qz, qw = qx/nrm, qy/nrm, qz/nrm, qw/nrm
    fx = 2*(qx*qz+qw*qy); fy = 2*(qy*qz-qw*qx); fz = 1-2*(qx*qx+qy*qy)
    hvx = head_vel(np.arctan2(fx, fz)); hvy = head_vel(np.arctan2(fy, np.sqrt(fx**2+fz**2)))
    glx, gly, glz = qrot(-qx, -qy, -qz, qw, ip("gaze_fwd_x"), ip("gaze_fwd_y"), ip("gaze_fwd_z"))
    gx = np.degrees(np.arctan2(glx, glz)); gy = np.degrees(np.arctan2(gly, glz))
    valid = (ip("gaze_valid") > 0.999) & (glz > 0.05) & np.isfinite(gx) & np.isfinite(gy)
    o1x, o1y, o1d = ip("obj1_angX"), ip("obj1_angY"), ip("obj1_dist")
    o2x, o2y, o2d = ip("obj2_angX"), ip("obj2_angY"), ip("obj2_dist")
    o3x, o3y, o3d = ip("obj3_angX"), ip("obj3_angY"), ip("obj3_dist")
    gvx, gvy = np.gradient(gx)/DT, np.gradient(gy)/DT
    F = np.column_stack([gx, gy, hvx, hvy, o1x, o1y, o1d, o2x, o2y, o2d, o3x, o3y, o3d]).astype(np.float32)

    if USE_IOR:                                    # fixation history: decayed gaze centroid + gaze speed
        a = 1.0 - math.exp(-DT/IOR_TAU)
        F = np.column_stack([F, ewma(gx, a), ewma(gy, a), np.sqrt(gvx**2 + gvy**2)]).astype(np.float32)
    if USE_MOTION:                                 # per-object angular velocity + motion-onset (rectified accel)
        cols = []
        for ox, oy, od in [(o1x, o1y, o1d), (o2x, o2y, o2d), (o3x, o3y, o3d)]:
            ovx, ovy = obj_vel(ox, od), obj_vel(oy, od)
            osp = np.sqrt(ovx**2 + ovy**2)
            onset = np.zeros_like(osp); onset[1:] = np.maximum(0.0, (osp[1:]-osp[:-1])/DT)
            cols += [ovx, ovy, onset]
        F = np.column_stack([F] + cols).astype(np.float32)

    return dict(F=F, gvx=gvx, gvy=gvy, valid=valid, n=grid.shape[0])


def windows(d, h):
    N, W = d["n"], SEQ; M = N-W+1-h
    wi = np.arange(M)[:, None] + np.arange(W)[None, :]
    X = d["F"][wi].reshape(M, W*NF)
    cur = np.arange(W-1, W-1+M); tgt = cur+h
    curg = d["F"][cur, 0:2]; futg = d["F"][tgt, 0:2]
    lin = np.column_stack([d["F"][cur, 0], d["F"][cur, 1], d["gvx"][cur], d["gvy"][cur],
                           d["F"][cur, 2], d["F"][cur, 3], d["F"][cur, 4], d["F"][cur, 5], d["F"][cur, 6]])
    m = d["valid"][cur] & d["valid"][tgt] & np.isfinite(futg).all(1) & np.isfinite(curg).all(1)
    return X[m], curg[m], futg[m], lin[m].astype(np.float32)


def predict(model, X):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            out.append(model(torch.from_numpy(X[i:i+4096]).float().to(DEV)).cpu().numpy())
    return np.vstack(out)


def std_stats(X):
    f = X.reshape(-1, NF); mean = f.mean(0); std = f.std(0); std[std < 1e-6] = 1
    return mean.astype(np.float32), std.astype(np.float32)


def apply_std(X, mean, std):
    return ((X.reshape(-1, SEQ, NF)-mean)/std).reshape(X.shape[0], SEQ*NF).astype(np.float32)


def train_eval(train_d, val_ds, test_ds, h):
    def build(ds):
        Xs, cs, fs, ls = [], [], [], []
        for d in ds:
            X, cg, fg, l = windows(d, h); Xs.append(X); cs.append(cg); fs.append(fg); ls.append(l)
        return np.vstack(Xs), np.vstack(cs), np.vstack(fs), np.vstack(ls)
    Xtr, curtr, futtr, ltr = build(train_d)
    Xva, curva, futva, lva = build(val_ds)
    Xte, curte, futte, lte = build(test_ds)

    mean, std = std_stats(Xtr)
    Xtr_s, Xva_s, Xte_s = apply_std(Xtr, mean, std), apply_std(Xva, mean, std), apply_std(Xte, mean, std)
    Rtr = (futtr-curtr).astype(np.float32)              # residual target

    # ---- linear baseline: ridge on standardised features, predicting the residual ----
    lmean, lstd = ltr.mean(0), ltr.std(0); lstd[lstd < 1e-6] = 1
    def lz(a): return (a-lmean)/lstd
    # errstate: macOS Accelerate BLAS raises spurious divide/overflow/invalid FP
    # flags on clean inputs (verified bit-identical to einsum); the assert below
    # still catches any real numerical failure.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        Xb = np.hstack([np.ones((len(ltr), 1)), lz(ltr)])
        lam = 1.0; A = Xb.T@Xb + lam*np.eye(Xb.shape[1]); A[0, 0] -= lam   # don't regularise bias
        Wl = np.linalg.solve(A, Xb.T@(futtr-curtr))
        lin_pred = curte + np.hstack([np.ones((len(lte), 1)), lz(lte)]) @ Wl
    assert np.isfinite(lin_pred).all(), "linear baseline produced non-finite predictions"

    # ---- DGaze ----
    model = DGaze_ET_GazeHeadObject(SEQ, NF, 2, 0.5).to(DEV); model.apply(weight_init)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR_MIN)
    crit = nn.L1Loss()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(Xtr_s).float(), torch.from_numpy(Rtr).float())
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True)  # avoid a size-1 final batch (BatchNorm)
    sub = np.random.RandomState(0).choice(len(Xtr_s), min(8000, len(Xtr_s)), replace=False)
    vsub = np.random.RandomState(1).choice(len(Xva_s), min(8000, len(Xva_s)), replace=False)
    best = {"val": 1e18, "ep": 0, "train": 0., "state": None}
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEV), yb.to(DEV); opt.zero_grad()
            loss = crit(model(xb), yb); loss.backward(); opt.step()
        sched.step()
        tr_err = ang_dist(futtr[sub], curtr[sub] + predict(model, Xtr_s[sub])).mean()
        va_err = ang_dist(futva[vsub], curva[vsub] + predict(model, Xva_s[vsub])).mean()
        if va_err < best["val"]:
            best = {"val": va_err, "ep": ep+1, "train": tr_err,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        if ep == 0 or (ep+1) % 5 == 0:
            print(f"    epoch {ep+1:2d}/{EPOCHS}  lr={opt.param_groups[0]['lr']:.1e}  "
                  f"train_err={tr_err:5.2f}  val_err={va_err:5.2f}  gap={va_err-tr_err:+5.2f}", flush=True)

    model.load_state_dict(best["state"])
    dpred = curte + predict(model, Xte_s)
    return {"n": len(futte),
            "DGaze (residual)": ang_dist(futte, dpred),
            "linear (ridge)": ang_dist(futte, lin_pred),
            "persistence": ang_dist(futte, curte),
            "best_ep": best["ep"], "val": best["val"], "train": best["train"]}


def participant_of(path):
    """Canonical participant id from gaze_data_DATE_TIME_PID.csv. A trailing -roh / _r
    researcher suffix is stripped so P003-roh and P003_r both collapse to P003."""
    base = os.path.basename(path).replace(".csv", "")
    parts = base.split("_", 4)
    pid = parts[4] if len(parts) > 4 else parts[-1]
    return re.sub(r"[_-](roh|r)$", "", pid, flags=re.I)


def split_by(sess, groups, test_p, val_p):
    held = set(groups[test_p]) | set(groups[val_p])
    train_d = [sess[i] for i in range(len(sess)) if i not in held]
    return train_d, [sess[i] for i in groups[val_p]], [sess[i] for i in groups[test_p]]


def report_horizon(r, ms):
    print(f"\n+{ms} ms  (test n={r['n']:,})  [best val @ epoch {r['best_ep']}]")
    for k in ["DGaze (residual)", "linear (ridge)", "persistence"]:
        e = r[k]
        print(f"  {k:<22} mean={e.mean():6.2f}  median={np.median(e):6.2f}  p90={np.percentile(e,90):6.2f}")
    dg = r["DGaze (residual)"].mean(); li = r["linear (ridge)"].mean(); pe = r["persistence"].mean()
    bar = min(li, pe); btag = "linear" if li <= pe else "persistence"
    print(f"  overfit check: train_err={r['train']:.2f}  val_err={r['val']:.2f}  test_err={dg:.2f}  "
          f"(gap {r['val']-r['train']:+.2f})")
    print(f"  -> DGaze vs {btag} (the bar): {100*(bar-dg)/bar:+.1f}% mean-error change")


def run_one(sess, groups, test_p, val_p):
    train_d, val_ds, test_ds = split_by(sess, groups, test_p, val_p)
    print(f"split: test={test_p} ({len(test_ds)} sess) | val={val_p} ({len(val_ds)} sess) | "
          f"train={len(groups)-2} participants ({len(train_d)} sess)")
    print("=" * 84)
    for ms in HOR_MS:
        h = ms // int(DT*1000)
        print(f"\n--- training +{ms} ms model ({EPOCHS} epochs) ---", flush=True)
        report_horizon(train_eval(train_d, val_ds, test_ds, h), ms)


def run_lopo(sess, groups, ranked, val_p):
    n = len(ranked)
    print(f"LEAVE-ONE-PARTICIPANT-OUT  ({n} folds x {len(HOR_MS)} horizons = "
          f"{n*len(HOR_MS)} trainings - this takes a while)")
    print("=" * 84)
    res = {ms: {} for ms in HOR_MS}
    for fold, tp in enumerate(ranked, 1):
        vp = val_p if (val_p and val_p != tp) else next(p for p in ranked if p != tp)
        train_d, val_ds, test_ds = split_by(sess, groups, tp, vp)
        print(f"\n[fold {fold}/{n}] test={tp} ({len(test_ds)} sess)  val={vp}  train={len(train_d)} sess", flush=True)
        for ms in HOR_MS:
            h = ms // int(DT*1000)
            r = train_eval(train_d, val_ds, test_ds, h)
            res[ms][tp] = (r["DGaze (residual)"].mean(), r["linear (ridge)"].mean(), r["persistence"].mean())
            print(f"    +{ms}ms: DGaze={res[ms][tp][0]:.2f}  lin={res[ms][tp][1]:.2f}  persist={res[ms][tp][2]:.2f}", flush=True)
    print("\n" + "=" * 84)
    print("LOPO summary (mean +/- std of per-participant test error, deg)")
    for ms in HOR_MS:
        v = np.array(list(res[ms].values()))                 # cols: DGaze, linear, persistence
        dg, li, pe = v[:, 0], v[:, 1], v[:, 2]
        print(f"  +{ms:3d}ms  DGaze {dg.mean():.2f}+/-{dg.std():.2f}   lin {li.mean():.2f}+/-{li.std():.2f}   "
              f"persist {pe.mean():.2f}+/-{pe.std():.2f}   (DGaze<persist in {int((dg<pe).sum())}/{len(dg)})")


def main():
    global EPOCHS, BATCH, NF, USE_IOR, USE_MOTION
    argv = sys.argv[1:]
    lopo = "--lopo" in argv
    test_p = val_p = None
    pats = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--lopo":
            i += 1
        elif a == "--test" and i + 1 < len(argv):
            test_p = argv[i + 1]; i += 2
        elif a == "--val" and i + 1 < len(argv):
            val_p = argv[i + 1]; i += 2
        elif a == "--epochs" and i + 1 < len(argv):
            EPOCHS = int(argv[i + 1]); i += 2
        elif a == "--batch" and i + 1 < len(argv):
            BATCH = int(argv[i + 1]); i += 2
        elif a == "--ior":
            USE_IOR = True; i += 1
        elif a == "--motion":
            USE_MOTION = True; i += 1
        else:
            pats.append(a); i += 1
    NF = 13 + (3 if USE_IOR else 0) + (9 if USE_MOTION else 0)
    files = sorted(set(f for p in (pats or ["~/Desktop/headset_data/dataset/*.csv"])
                       for f in glob.glob(os.path.expanduser(p), recursive=True)))
    if not files:
        print("no files matched", pats); return
    sess = [prep(f) for f in files]
    groups = OrderedDict()
    for j, f in enumerate(files):
        groups.setdefault(participant_of(f), []).append(j)
    if len(groups) < 2:
        print("need >=2 participants to hold out val/test; got", list(groups)); return
    ranked = sorted(groups, key=lambda p: -max(sess[i]["n"] for i in groups[p]))   # by largest single session
    print("=" * 84)
    feats = "base" + ("+ior" if USE_IOR else "") + ("+motion" if USE_MOTION else "")
    print(f"Phase 5 context-aware  (residual; features={feats}, NF={NF})  device={DEV}  epochs={EPOCHS} batch={BATCH}")
    print(f"{len(files)} sessions across {len(groups)} participants: "
          + ", ".join(f"{p}x{len(idx)}" if len(idx) > 1 else p for p, idx in groups.items()))
    if lopo:
        run_lopo(sess, groups, ranked, val_p)
    else:
        tp = test_p or ranked[0]
        vp = val_p or next(p for p in ranked if p != tp)
        if tp not in groups or vp not in groups:
            print(f"unknown participant (test={tp}, val={vp}); have {list(groups)}"); return
        if vp == tp:
            vp = next(p for p in ranked if p != tp)
        run_one(sess, groups, tp, vp)
    print("\n" + "=" * 84)


if __name__ == "__main__":
    main()

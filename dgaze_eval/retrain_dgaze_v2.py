#!/usr/bin/env python3
# Phase 4b (IMPROVED): retrain DGaze_ET_GazeHeadObject with three fixes over the
# vanilla recipe that under-fit and lost to persistence:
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
#   python3 retrain_dgaze_v2.py                          # auto participant holdout
#   python3 retrain_dgaze_v2.py --test P0021 --val P004  # designate held-out people
#   python3 retrain_dgaze_v2.py --lopo                   # leave-one-participant-out CV
#   python3 retrain_dgaze_v2.py --lopo --horizon-matrix  # + horizon-mismatch (jitter) matrix
#   python3 retrain_dgaze_v2.py --ablate-objects         # object-geometry screen (1 split)
#   python3 retrain_dgaze_v2.py --lopo --ablate-objects  # object-geometry ablation, full CV
#   python3 retrain_dgaze_v2.py "<glob1>" "<glob2>" ...  # custom file set
# Tuning: append --epochs N (default 50) or --batch N (default 1024) to any command above.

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

# Feature layout of one time step (see prep): 0-1 gaze, 2-3 head angular velocity,
# 4-12 the three nearest objects as (angX, angY, dist).
OBJ_FEATS = list(range(4, 13))
ZERO_FEATS = []          # set by --ablate-objects; empty means no ablation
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


def prep(path):
    r = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8", invalid_raise=False)
    def c(k): return r[k].astype(np.float64)
    t = c("t_ms")
    keep = np.isfinite(t) & np.isfinite(c("head_qw")) & np.isfinite(c("gaze_fwd_x"))
    t0 = float(t[keep][0])                              # first kept raw t_ms (for saliency alignment)
    t = (t[keep]-t0)/1000.0; o = np.argsort(t, kind="stable"); t = t[o]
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
    F = np.column_stack([gx, gy, hvx, hvy,
        ip("obj1_angX"), ip("obj1_angY"), ip("obj1_dist"),
        ip("obj2_angX"), ip("obj2_angY"), ip("obj2_dist"),
        ip("obj3_angX"), ip("obj3_angY"), ip("obj3_dist")]).astype(np.float32)
    return dict(F=F, gvx=np.gradient(gx)/DT, gvy=np.gradient(gy)/DT, valid=valid, n=grid.shape[0],
                t=grid, t0=t0)


def zeroed(Xw):
    """Zero the ablated feature channels in the model input, in place.

    Capacity-matched by construction: the network keeps every parameter and every
    layer, the channel simply carries no information. This is deliberately applied to
    the model's input tensor only -- the arrays the persistence and ridge baselines are
    computed from are untouched, so both arms of an ablation are scored against
    identical baselines."""
    if ZERO_FEATS:
        Xw[:, :, ZERO_FEATS] = 0.0
    return Xw


def windows(d, h):
    N, W = d["n"], SEQ; M = N-W+1-h
    wi = np.arange(M)[:, None] + np.arange(W)[None, :]
    X = zeroed(d["F"][wi]).reshape(M, W*NF)
    cur = np.arange(W-1, W-1+M); tgt = cur+h
    curg = d["F"][cur, 0:2]; futg = d["F"][tgt, 0:2]
    lin = np.column_stack([d["F"][cur, 0], d["F"][cur, 1], d["gvx"][cur], d["gvy"][cur],
                           d["F"][cur, 2], d["F"][cur, 3], d["F"][cur, 4], d["F"][cur, 5], d["F"][cur, 6]])
    m = d["valid"][cur] & d["valid"][tgt] & np.isfinite(futg).all(1) & np.isfinite(curg).all(1)
    return X[m], curg[m], futg[m], lin[m].astype(np.float32)


def windows_multi(d, hs):
    """Windows ending at cur, with the target gaze taken at cur+h for every h in hs.

    Unlike windows(), the set of usable windows is common to all horizons: it is limited
    by the largest h, and a window is kept only if the tracker was valid at cur AND at
    every target time. That matters for the mismatch matrix -- a model evaluated at
    several horizons must be scored on identical inputs, or a difference between
    horizons could come from a difference in which frames were tested rather than from
    the horizon itself."""
    N, W = d["n"], SEQ
    M = N - W + 1 - max(hs)
    if M <= 0:
        empty = np.zeros((0, W * NF), np.float32)
        return empty, np.zeros((0, 2), np.float32), {h: np.zeros((0, 2), np.float32) for h in hs}
    wi = np.arange(M)[:, None] + np.arange(W)[None, :]
    X = zeroed(d["F"][wi]).reshape(M, W * NF)
    cur = np.arange(W - 1, W - 1 + M)
    curg = d["F"][cur, 0:2]
    m = d["valid"][cur] & np.isfinite(curg).all(1)
    futs = {}
    for h in hs:
        tgt = cur + h
        futs[h] = d["F"][tgt, 0:2]
        m = m & d["valid"][tgt] & np.isfinite(futs[h]).all(1)
    return X[m], curg[m], {h: futs[h][m] for h in hs}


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


def train_eval(train_d, val_ds, test_ds, h, eval_hs=None, seed=None):
    """Train a model for horizon h. If eval_hs is given, additionally score that one
    model against targets at each of those horizons on a common window set -- the
    horizon-mismatch measurement of the jitter analysis. If seed is given, weight
    initialisation and batch shuffling are made reproducible, so two arms of an
    ablation start from identical weights and see identical batch order."""
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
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

    # ---- DGaze v2 ----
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

    if eval_hs is not None:
        # Score this one model against several arrival times. The model always emits the
        # gaze change it was trained to emit (for horizon h); only the target moves, which
        # is exactly what happens when a frame arrives earlier or later than expected.
        Xs, cs, fs = [], [], {hh: [] for hh in eval_hs}
        for d in test_ds:
            X, cg, fg = windows_multi(d, eval_hs)
            Xs.append(X); cs.append(cg)
            for hh in eval_hs:
                fs[hh].append(fg[hh])
        Xm, curm = np.vstack(Xs), np.vstack(cs)
        pred = curm + predict(model, apply_std(Xm, mean, std))
        return {"n": len(curm), "best_ep": best["ep"], "val": best["val"], "train": best["train"],
                "mismatch": {hh: {"model": ang_dist(np.vstack(fs[hh]), pred).mean(),
                                  "persistence": ang_dist(np.vstack(fs[hh]), curm).mean()}
                             for hh in eval_hs}}

    dpred = curte + predict(model, Xte_s)
    return {"n": len(futte),
            "DGaze v2 (residual)": ang_dist(futte, dpred),
            "linear (ridge)": ang_dist(futte, lin_pred),
            "persistence": ang_dist(futte, curte),
            "fixed (centre)": ang_dist(futte, np.zeros_like(futte)),   # gaze eccentricity (for Phase 6 sim)
            "best_ep": best["ep"], "val": best["val"], "train": best["train"]}


def is_rerecording(csv):
    """The frame-enabled (saliency) sessions are RE-RECORDINGS of people already in the
    original wave, under new participant ids. Keeping both leaks the same human across
    the train/test boundary in LOPO -- the id differs, the person does not. Mirrors
    _is_rerecording() in split_render_sim.py, which has always excluded them."""
    stem = os.path.basename(csv).replace(".csv", "")
    return os.path.exists(os.path.expanduser(f"~/Desktop/headset_data/saliency_{stem}.npz"))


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
    for k in ["DGaze v2 (residual)", "linear (ridge)", "persistence"]:
        e = r[k]
        print(f"  {k:<22} mean={e.mean():6.2f}  median={np.median(e):6.2f}  p90={np.percentile(e,90):6.2f}")
    dg = r["DGaze v2 (residual)"].mean(); li = r["linear (ridge)"].mean(); pe = r["persistence"].mean()
    bar = min(li, pe); btag = "linear" if li <= pe else "persistence"
    print(f"  overfit check: train_err={r['train']:.2f}  val_err={r['val']:.2f}  test_err={dg:.2f}  "
          f"(gap {r['val']-r['train']:+.2f})")
    print(f"  -> DGaze v2 vs {btag} (the bar): {100*(bar-dg)/bar:+.1f}% mean-error change")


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
            res[ms][tp] = (r["DGaze v2 (residual)"].mean(), r["linear (ridge)"].mean(), r["persistence"].mean())
            print(f"    +{ms}ms: DGaze={res[ms][tp][0]:.2f}  lin={res[ms][tp][1]:.2f}  persist={res[ms][tp][2]:.2f}", flush=True)
    print("\n" + "=" * 84)
    print("LOPO summary (mean +/- std of per-participant test error, deg)")
    for ms in HOR_MS:
        v = np.array(list(res[ms].values()))                 # cols: DGaze, linear, persistence
        dg, li, pe = v[:, 0], v[:, 1], v[:, 2]
        print(f"  +{ms:3d}ms  DGaze {dg.mean():.2f}+/-{dg.std():.2f}   lin {li.mean():.2f}+/-{li.std():.2f}   "
              f"persist {pe.mean():.2f}+/-{pe.std():.2f}   (DGaze<persist in {int((dg<pe).sum())}/{len(dg)})")


def run_object_ablation(sess, groups, ranked, val_p, lopo):
    """Capacity-matched, seed-matched ablation of the object-geometry channels.

    Both arms are trained inside one sweep from the same seed, rather than comparing a
    new no-object run against an older with-object log: that would confound the ablation
    with seed variance, which is the confound this ablation exists to avoid. The
    architecture, parameter count, optimiser and batch order are identical between arms;
    only the information in features 4-12 differs.

    Without --lopo this runs a single split as a cheap screen (the strategy used for the
    motion-onset features); with --lopo it is the full cross-validated result."""
    global ZERO_FEATS
    tests = ranked if lopo else ranked[:1]
    n = len(tests)
    print(f"OBJECT-GEOMETRY ABLATION  ({n} fold(s) x {len(HOR_MS)} horizons x 2 arms = "
          f"{n*len(HOR_MS)*2} trainings)")
    print(f"ablated feature indices: {OBJ_FEATS}  (obj1/2/3 angX, angY, dist)")
    print("capacity-matched: identical architecture and parameter count, input zeroed")
    print("=" * 84)
    res = {ms: {} for ms in HOR_MS}
    for fold, tp in enumerate(tests, 1):
        vp = val_p if (val_p and val_p != tp) else next(p for p in ranked if p != tp)
        train_d, val_ds, test_ds = split_by(sess, groups, tp, vp)
        print(f"\n[fold {fold}/{n}] test={tp} ({len(test_ds)} sess)  val={vp}  "
              f"train={len(train_d)} sess", flush=True)
        for ms in HOR_MS:
            h = ms // int(DT*1000)
            seed = 1000 * fold + ms                    # identical across the two arms
            ZERO_FEATS = []
            rw = train_eval(train_d, val_ds, test_ds, h, seed=seed)
            ZERO_FEATS = list(OBJ_FEATS)
            rn = train_eval(train_d, val_ds, test_ds, h, seed=seed)
            ZERO_FEATS = []
            w = rw["DGaze v2 (residual)"].mean()
            no = rn["DGaze v2 (residual)"].mean()
            pe, pe2 = rw["persistence"].mean(), rn["persistence"].mean()
            # The baselines see no ablated input, so they must be bit-identical between
            # arms; if they are not, the ablation has leaked into the reference.
            assert abs(pe - pe2) < 1e-9, f"persistence differs between arms ({pe} vs {pe2})"
            res[ms][tp] = (w, no, pe)
            print(f"    +{ms}ms: with_obj={w:.3f}  no_obj={no:.3f}  persist={pe:.3f}  "
                  f"gain={100*(no-w)/no:+.2f}%", flush=True)
    print("\n" + "=" * 84)
    print("OBJECT-GEOMETRY ABLATION SUMMARY (mean +/- std over folds, deg)")
    print("A positive gain means the object channels help.")
    for ms in HOR_MS:
        v = np.array(list(res[ms].values()))
        w, no = v[:, 0], v[:, 1]
        line = (f"  +{ms:3d}ms  with {w.mean():.3f}+/-{w.std():.3f}   "
                f"without {no.mean():.3f}+/-{no.std():.3f}   "
                f"gain {100*(no.mean()-w.mean())/no.mean():+.2f}%   "
                f"(objects help in {int((w < no).sum())}/{len(w)})")
        if lopo and len(w) > 5:
            from scipy.stats import wilcoxon
            line += f"   p={wilcoxon(w, no).pvalue:.4f}"
        print(line)


def run_matrix(sess, groups, ranked, val_p):
    """Horizon-mismatch matrix: every training horizon scored at every arrival horizon.

    Costs the same trainings as a plain LOPO sweep -- each trained model is simply
    evaluated three ways instead of once, and evaluation is inference only."""
    n = len(ranked)
    print(f"HORIZON MISMATCH MATRIX  ({n} folds x {len(HOR_MS)} horizons = "
          f"{n*len(HOR_MS)} trainings, each scored at {len(HOR_MS)} arrival times)")
    print("=" * 84)
    hs = [ms // int(DT*1000) for ms in HOR_MS]
    res = {tr: {ev: {} for ev in HOR_MS} for tr in HOR_MS}
    for fold, tp in enumerate(ranked, 1):
        vp = val_p if (val_p and val_p != tp) else next(p for p in ranked if p != tp)
        train_d, val_ds, test_ds = split_by(sess, groups, tp, vp)
        print(f"\n[fold {fold}/{n}] test={tp} ({len(test_ds)} sess)  val={vp}  train={len(train_d)} sess", flush=True)
        for tr_ms in HOR_MS:
            r = train_eval(train_d, val_ds, test_ds, tr_ms // int(DT*1000), eval_hs=hs)
            print(f"  train=+{tr_ms}ms (test n={r['n']:,})", flush=True)
            for ev_ms in HOR_MS:
                m = r["mismatch"][ev_ms // int(DT*1000)]
                res[tr_ms][ev_ms][tp] = (m["model"], m["persistence"])
                tag = "matched" if tr_ms == ev_ms else "MISMATCH"
                print(f"    eval=+{ev_ms}ms: DGaze={m['model']:.2f}  persist={m['persistence']:.2f}  {tag}",
                      flush=True)
    # Self-check, in the spirit of computing every quantity a second way: persistence
    # depends only on the arrival time, never on which model was trained, so it must be
    # identical down each eval column. If it is not, the columns are being scored on
    # different windows and the whole matrix is meaningless.
    for ev_ms in HOR_MS:
        cols = [tuple((pid, round(v[1], 6)) for pid, v in sorted(res[tr_ms][ev_ms].items()))
                for tr_ms in HOR_MS]
        assert len(set(cols)) == 1, (
            f"persistence at eval=+{ev_ms}ms differs by training horizon -- the eval "
            f"columns are not on a common window set")

    print("\n" + "=" * 84)
    print("MISMATCH SUMMARY (mean +/- std of per-participant test error, deg)")
    print("A model is useful under jitter only if it still beats persistence at the")
    print("arrival time that actually occurred -- that is the 'beats' column.")
    print("(Persistence is constant down each eval column by construction, and asserted.)")
    for tr_ms in HOR_MS:
        for ev_ms in HOR_MS:
            v = np.array(list(res[tr_ms][ev_ms].values()))
            dg, pe = v[:, 0], v[:, 1]
            tag = "matched " if tr_ms == ev_ms else "mismatch"
            print(f"  train=+{tr_ms:3d}ms eval=+{ev_ms:3d}ms  {tag}  "
                  f"DGaze {dg.mean():.2f}+/-{dg.std():.2f}   persist {pe.mean():.2f}+/-{pe.std():.2f}   "
                  f"beats {int((dg < pe).sum())}/{len(dg)}")


def main():
    global EPOCHS, BATCH
    argv = sys.argv[1:]
    lopo = "--lopo" in argv
    matrix = "--horizon-matrix" in argv
    ablate_obj = "--ablate-objects" in argv
    keep_rerec = "--include-rerecordings" in argv
    test_p = val_p = None
    pats = []
    i = 0
    known = {"--lopo", "--horizon-matrix", "--ablate-objects", "--include-rerecordings"}
    while i < len(argv):
        a = argv[i]
        if a in known:
            i += 1
        elif a == "--test" and i + 1 < len(argv):
            test_p = argv[i + 1]; i += 2
        elif a == "--val" and i + 1 < len(argv):
            val_p = argv[i + 1]; i += 2
        elif a == "--epochs" and i + 1 < len(argv):
            EPOCHS = int(argv[i + 1]); i += 2
        elif a == "--batch" and i + 1 < len(argv):
            BATCH = int(argv[i + 1]); i += 2
        elif a.startswith("--"):
            # Without this an unknown flag falls through to the glob list and the script
            # exits with "no files matched", which points at the data rather than the typo.
            print(f"unknown option {a}\n"
                  f"  known: --lopo --horizon-matrix --ablate-objects "
                  f"--include-rerecordings --test P --val P --epochs N --batch N")
            return
        else:
            pats.append(a); i += 1
    files = sorted(set(f for p in (pats or ["~/Desktop/headset_data/dataset/*.csv"])
                       for f in glob.glob(os.path.expanduser(p), recursive=True)))
    if not files:
        print("no files matched", pats); return

    # Exclude re-recordings by default. When the headline LOPO result was produced the
    # dataset directory held only the 16 original sessions, so a bare --lopo was safe;
    # it now also holds the 12 frame-enabled re-recordings, and without this filter a
    # bare --lopo silently becomes a leaky 28-fold sweep.
    if not keep_rerec:
        rerec = [f for f in files if is_rerecording(f)]
        if rerec:
            files = [f for f in files if not is_rerecording(f)]
            print(f"excluding {len(rerec)} frame-enabled re-recording(s) to keep folds "
                  f"person-disjoint; pass --include-rerecordings to override")
    if not files:
        print("every matched file was a re-recording; nothing to do"); return
    sess = [prep(f) for f in files]
    groups = OrderedDict()
    for j, f in enumerate(files):
        groups.setdefault(participant_of(f), []).append(j)
    if len(groups) < 3:
        # test + val are both held out, so 2 participants leaves nothing to train on and
        # fails deep inside numpy with "need at least one array to concatenate".
        print(f"need >=3 participants (test + val + train); got {len(groups)}: "
              f"{list(groups)}"); return
    ranked = sorted(groups, key=lambda p: -max(sess[i]["n"] for i in groups[p]))   # by largest single session
    print("=" * 84)
    print(f"Phase 4b IMPROVED  (residual + cosine lr + standardised inputs)  device={DEV}  epochs={EPOCHS} batch={BATCH}")
    print(f"{len(files)} sessions across {len(groups)} participants: "
          + ", ".join(f"{p}x{len(idx)}" if len(idx) > 1 else p for p, idx in groups.items()))
    if ablate_obj:
        run_object_ablation(sess, groups, ranked, val_p, lopo)
    elif matrix:
        run_matrix(sess, groups, ranked, val_p)
    elif lopo:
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

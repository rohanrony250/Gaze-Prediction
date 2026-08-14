#!/usr/bin/env python3
# Phase 4b (TRANSFER LEARNING): fine-tune the AUTHORS' pretrained
# DGaze_100_GazeHeadObject checkpoint on our recordings, instead of training
# from scratch (which under-fit) or using the checkpoint as-is (which lost to
# persistence due to domain shift).
#
# Faithful-to-pretrained conventions (deliberately NOT v2's tricks):
#   - RAW features (no standardisation) -- the pretrained weights expect them.
#   - ABSOLUTE gaze target (not residual) -- same reason.
# Transfer recipe:
#   - load authors' weights (strip DataParallel 'module.' prefix)
#   - low LR (default 1e-4) + cosine decay, best-val early stopping
#   - optional --freeze-backbone: train only the PrdFC head; SeqCNN1D is frozen
#     AND kept in eval mode so its BatchNorm running stats don't drift.
# Horizons: +100 ms is a true fine-tune (checkpoint was trained for +100 ms);
# +150/+300 ms warm-start from the same weights toward the new target.
# Also reports the pretrained checkpoint ZERO-SHOT (no training) per horizon.
#
#   python3 retrain_dgaze_finetune.py "<glob1>" "<glob2>" [--freeze-backbone]
#                                     [--lr 1e-4] [--epochs 30]

import argparse
import glob
import math
import os
import sys

import numpy as np

DGAZE = "/Users/rohanrony/Desktop/TCD/Research/DGaze-master/DGaze"
CKPT = os.path.join(DGAZE, "checkpoint", "DGaze_100_GazeHeadObject",
                    "checkpoint_epoch_030.tar")
sys.path.insert(0, DGAZE)
import torch
import torch.nn as nn
from models.DGazeModels import DGaze_ET_GazeHeadObject

torch.manual_seed(0); np.random.seed(0)
DEV = torch.device("mps" if torch.backends.mps.is_available()
                   else ("cuda" if torch.cuda.is_available() else "cpu"))

DT = 0.010; SEQ = 50; NF = 13; VEL = 700.0
HOR_MS = [100, 150, 300]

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
    F = np.column_stack([gx, gy, hvx, hvy,
        ip("obj1_angX"), ip("obj1_angY"), ip("obj1_dist"),
        ip("obj2_angX"), ip("obj2_angY"), ip("obj2_dist"),
        ip("obj3_angX"), ip("obj3_angY"), ip("obj3_dist")]).astype(np.float32)
    return dict(F=F, gvx=np.gradient(gx)/DT, gvy=np.gradient(gy)/DT, valid=valid, n=grid.shape[0])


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


def load_pretrained():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in ck["model_state_dict"].items()}
    model = DGaze_ET_GazeHeadObject(SEQ, NF, 2, 0.5)
    model.load_state_dict(sd, strict=True)
    return model.to(DEV)


def predict(model, X):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            out.append(model(torch.from_numpy(X[i:i+4096]).float().to(DEV)).cpu().numpy())
    return np.vstack(out)


def train_eval(train_d, val_d, test_d, h, args):
    def build(ds):
        Xs, cs, fs, ls = [], [], [], []
        for d in ds:
            X, cg, fg, l = windows(d, h); Xs.append(X); cs.append(cg); fs.append(fg); ls.append(l)
        return np.vstack(Xs), np.vstack(cs), np.vstack(fs), np.vstack(ls)
    Xtr, curtr, futtr, ltr = build(train_d)
    Xva, curva, futva, _ = build([val_d])
    Xte, curte, futte, lte = build([test_d])

    # ---- baselines on the identical test set ----
    lmean, lstd = ltr.mean(0), ltr.std(0); lstd[lstd < 1e-6] = 1
    def lz(a): return (a-lmean)/lstd
    # errstate: macOS Accelerate BLAS raises spurious divide/overflow/invalid FP
    # flags on clean inputs (verified bit-identical to einsum); the assert below
    # still catches any real numerical failure.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        Xb = np.hstack([np.ones((len(ltr), 1)), lz(ltr)])
        lam = 1.0; A = Xb.T@Xb + lam*np.eye(Xb.shape[1]); A[0, 0] -= lam
        Wl = np.linalg.solve(A, Xb.T@(futtr-curtr))
        lin_pred = curte + np.hstack([np.ones((len(lte), 1)), lz(lte)]) @ Wl
    assert np.isfinite(lin_pred).all(), "linear baseline produced non-finite predictions"

    # ---- pretrained, zero-shot (no training) ----
    model = load_pretrained()
    zs_pred = predict(model, Xte)

    # ---- fine-tune ----
    if args.freeze_backbone:
        for p in model.SeqCNN1D.parameters():
            p.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"    fine-tuning {n_tr:,}/{n_all:,} params "
          f"({'head only' if args.freeze_backbone else 'all layers'}), lr={args.lr:g}", flush=True)

    opt = torch.optim.Adam(trainable, lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr*0.01)
    crit = nn.L1Loss()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(Xtr).float(), torch.from_numpy(futtr).float())
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
    sub = np.random.RandomState(0).choice(len(Xtr), min(8000, len(Xtr)), replace=False)

    best = {"val": 1e18, "ep": 0, "train": 0., "state": None}
    for ep in range(args.epochs):
        model.train()
        if args.freeze_backbone:
            model.SeqCNN1D.eval()          # keep BatchNorm running stats frozen too
        for xb, yb in dl:
            xb, yb = xb.to(DEV), yb.to(DEV); opt.zero_grad()
            loss = crit(model(xb), yb); loss.backward(); opt.step()
        sched.step()
        tr_err = ang_dist(futtr[sub], predict(model, Xtr[sub])).mean()
        va_err = ang_dist(futva, predict(model, Xva)).mean()
        if va_err < best["val"]:
            best = {"val": va_err, "ep": ep+1, "train": tr_err,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        print(f"    epoch {ep+1:2d}/{args.epochs}  lr={opt.param_groups[0]['lr']:.1e}  "
              f"train_err={tr_err:5.2f}  val_err={va_err:5.2f}  gap={va_err-tr_err:+5.2f}", flush=True)

    model.load_state_dict(best["state"])
    ft_pred = predict(model, Xte)
    return {"n": len(futte),
            "DGaze fine-tuned": ang_dist(futte, ft_pred),
            "pretrained zero-shot": ang_dist(futte, zs_pred),
            "linear (ridge)": ang_dist(futte, lin_pred),
            "persistence": ang_dist(futte, curte),
            "best_ep": best["ep"], "val": best["val"], "train": best["train"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("globs", nargs="*", default=["~/Desktop/headset_data/dataset/*.csv"])
    ap.add_argument("--freeze-backbone", action="store_true",
                    help="train only the PrdFC head; SeqCNN1D stays frozen (incl. BatchNorm stats)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    files = []
    for p in args.globs:
        files += glob.glob(os.path.expanduser(p), recursive=True)
    files = sorted(set(files))
    sess = [prep(f) for f in files]
    order = list(np.argsort([d["n"] for d in sess])[::-1])
    test_i, val_i = int(order[0]), int(order[1])
    train_d = [d for i, d in enumerate(sess) if i not in (test_i, val_i)]
    def tag(i): return os.path.basename(files[i]).replace("gaze_data_", "").replace(".csv", "")
    print("=" * 84)
    print(f"Phase 4b TRANSFER LEARNING  (authors' DGaze_100_GazeHeadObject -> our data)")
    print(f"device={DEV} | checkpoint: {os.path.relpath(CKPT, os.path.dirname(DGAZE))}")
    print(f"{len(sess)} sessions | train {len(train_d)} | val={tag(val_i)} ({sess[val_i]['n']}) | "
          f"test={tag(test_i)} ({sess[test_i]['n']})")
    print("=" * 84)
    for ms in HOR_MS:
        h = ms // int(DT*1000)
        kind = "true fine-tune" if ms == 100 else "warm-start (100ms weights, new target)"
        print(f"\n--- +{ms} ms: {kind}, {args.epochs} epochs ---", flush=True)
        r = train_eval(train_d, sess[val_i], sess[test_i], h, args)
        print(f"\n+{ms} ms  (test n={r['n']:,})  [best val @ epoch {r['best_ep']}]")
        for k in ["DGaze fine-tuned", "pretrained zero-shot", "linear (ridge)", "persistence"]:
            e = r[k]
            print(f"  {k:<22} mean={e.mean():6.2f}  median={np.median(e):6.2f}  p90={np.percentile(e,90):6.2f}")
        dg = r["DGaze fine-tuned"].mean(); li = r["linear (ridge)"].mean(); pe = r["persistence"].mean()
        zs = r["pretrained zero-shot"].mean()
        bar = min(li, pe); btag = "linear" if li <= pe else "persistence"
        print(f"  overfit check: train_err={r['train']:.2f}  val_err={r['val']:.2f}  test_err={dg:.2f}  "
              f"(gap {r['val']-r['train']:+.2f})")
        print(f"  -> fine-tune vs zero-shot: {100*(zs-dg)/zs:+.1f}% | "
              f"fine-tune vs {btag} (the bar): {100*(bar-dg)/bar:+.1f}%")
    print("\n" + "=" * 84)


if __name__ == "__main__":
    main()

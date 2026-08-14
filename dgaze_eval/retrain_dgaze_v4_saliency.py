#!/usr/bin/env python3
# retrain_dgaze_v4_saliency.py
# Stage 2: does saliency help on OUR data? Capacity-matched ablation on the 12 frame-enabled
# participants, mirroring saliency_ablation.py but on our sessions:
#   - one architecture, the full DGaze_ET (motion sequence encoder + saliency encoder);
#   - WITH arm: the real DeepGaze saliency (2 maps: current + ~250 ms-ago, per window);
#   - NO   arm: the SAME model with the saliency input zeroed (from scratch, seed-matched);
#   - residual target (predict gaze change, add current gaze back) - same as v2; persistence is the floor.
# Saliency comes from build_saliency.py's per-session .npz (t_ms + 24x24 maps), aligned to each
# window's current frame by timestamp.
#
#   python3 retrain_dgaze_v4_saliency.py                 # single split (auto holdout)
#   python3 retrain_dgaze_v4_saliency.py --lopo          # leave-one-participant-out (2 arms x 12 x 5 hor)
#   python3 retrain_dgaze_v4_saliency.py --test P0021 --val P0024

import sys, os, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import retrain_dgaze_v2 as v2                    # reuse prep, split, metric, recipe, device
import torch, torch.nn as nn
from models.DGazeModels import DGaze_ET          # full arch: sequence + saliency encoders
from models import weight_init

DEV, SEQ, NF, DT = v2.DEV, v2.SEQ, v2.NF, v2.DT
EPOCHS, BATCH, LR, LR_MIN, WD = v2.EPOCHS, v2.BATCH, v2.LR, v2.LR_MIN, v2.WD
EPOCHS = 30                                  # v2 val plateaus ~ep 20; 30 is safe and ~40% faster than 50,
                                             # and symmetric across arms so the saliency gap stays fair
HOR_MS = [100, 150, 300, 450, 600]           # extended past v2's 300 to test the saliency crossover
SALW, SALN = 24, 2
SEQSIZE = SEQ * NF                               # 650  (motion block)
SALSIZE = SALW * SALW * SALN                     # 1152 (saliency block)
HEADSET = os.path.expanduser("~/Desktop/headset_data")
DATASET = f"{HEADSET}/dataset"


def sal_path(csv):
    return f"{HEADSET}/saliency_{os.path.basename(csv).replace('.csv', '')}.npz"


def align_saliency(cur_t_s, t0_ms, sal_t_ms, maps):
    """Per window current-time (grid seconds) -> DGaze 2-map feature [current, ~250 ms ago], (M, 1152)."""
    q = cur_t_s * 1000.0 + t0_ms                                     # absolute ms of each window's current frame
    def look(x):                                                     # most-recent frame at/before time x
        return np.clip(np.searchsorted(sal_t_ms, x, side="right") - 1, 0, len(sal_t_ms) - 1)
    flat = maps.reshape(len(maps), -1)                               # (K, 576)
    return np.hstack([flat[look(q)], flat[look(q - 250.0)]]).astype(np.float32)


def windows_sal(d, h, sal_t_ms, maps):
    """Like v2.windows but returns motion+saliency (1802) input and current/future gaze."""
    N, W = d["n"], SEQ; M = N - W + 1 - h
    wi = np.arange(M)[:, None] + np.arange(W)[None, :]
    X = d["F"][wi].reshape(M, W * NF)
    cur = np.arange(W - 1, W - 1 + M); tgt = cur + h
    curg, futg = d["F"][cur, 0:2], d["F"][tgt, 0:2]
    m = d["valid"][cur] & d["valid"][tgt] & np.isfinite(futg).all(1) & np.isfinite(curg).all(1)
    sal = align_saliency(d["t"][cur[m]], d["t0"], sal_t_ms, maps)
    return np.hstack([X[m], sal]).astype(np.float32), curg[m], futg[m]


def zsal(X):
    X = X.copy(); X[:, SEQSIZE:] = 0.0; return X                     # capacity-matched "no-saliency"


def train_arm(Xtr, Rtr, Xva, curva, futva, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = DGaze_ET(SEQ, NF, SALW, SALN, 2, 0.5).to(DEV); model.apply(weight_init)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR_MIN)
    crit = nn.L1Loss()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(Xtr).float(), torch.from_numpy(Rtr).float())
    g = torch.Generator(); g.manual_seed(seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True, generator=g)
    vsub = np.random.RandomState(1).choice(len(Xva), min(8000, len(Xva)), replace=False)
    best = {"val": 1e18, "state": None}
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEV), yb.to(DEV); opt.zero_grad()
            loss = crit(model(xb), yb); loss.backward(); opt.step()
        sched.step()
        va = v2.ang_dist(futva[vsub], curva[vsub] + v2.predict(model, Xva[vsub])).mean()
        if va < best["val"]:
            best = {"val": va, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"]); return model


def train_eval_sal(train, val, test, h, seed=0):
    def build(ds):
        Xs, cs, fs = [], [], []
        for d, st, mp in ds:
            X, cg, fg = windows_sal(d, h, st, mp); Xs.append(X); cs.append(cg); fs.append(fg)
        return np.vstack(Xs), np.vstack(cs), np.vstack(fs)
    Xtr, curtr, futtr = build(train); Xva, curva, futva = build(val); Xte, curte, futte = build(test)
    m = Xtr.mean(0); s = Xtr.std(0); s[s < 1e-6] = 1.0                # standardise on train (whole 1802)
    Xtr, Xva, Xte = (Xtr - m) / s, (Xva - m) / s, (Xte - m) / s
    R = (futtr - curtr).astype(np.float32)                           # residual target
    out = {"n": len(futte), "persistence": v2.ang_dist(futte, curte)}
    for tag, tr, va, te in [("with", Xtr, Xva, Xte), ("no", zsal(Xtr), zsal(Xva), zsal(Xte))]:
        mdl = train_arm(tr, R, va, curva, futva, seed)
        out[tag] = v2.ang_dist(futte, curte + v2.predict(mdl, te))
    return out


def report(out, ms):
    w, n, p = out["with"].mean(), out["no"].mean(), out["persistence"].mean()
    print(f"  +{ms}ms (n={out['n']:,})  with-sal={w:.2f}  no-sal={n:.2f}  persist={p:.2f}  "
          f"saliency gain={100 * (n - w) / n:+.1f}%", flush=True)
    return w, n, p


def load(csv):
    z = np.load(sal_path(csv))
    return v2.prep(csv), z["t_ms"].astype(np.float64), z["maps"]


def main():
    argv = sys.argv[1:]
    lopo = "--lopo" in argv
    test_p = argv[argv.index("--test") + 1] if "--test" in argv else None
    val_p = argv[argv.index("--val") + 1] if "--val" in argv else None
    csvs = sorted(c for c in glob.glob(f"{DATASET}/*.csv") if os.path.exists(sal_path(c)))
    groups = {}
    for i, c in enumerate(csvs):
        groups.setdefault(v2.participant_of(c), []).append(i)
    parts = list(groups)
    print(f"device={DEV}  {len(csvs)} frame-enabled sessions, {len(parts)} participants: {', '.join(parts)}")
    print("loading + preprocessing...", flush=True)
    loaded = [load(c) for c in csvs]
    ranked = sorted(parts, key=lambda p: -sum(loaded[i][0]["n"] for i in groups[p]))
    if lopo:
        res = {ms: {} for ms in HOR_MS}
        for fold, tp in enumerate(ranked, 1):
            vp = val_p if (val_p and val_p != tp) else next(p for p in ranked if p != tp)
            tr, va, te = v2.split_by(loaded, groups, tp, vp)
            print(f"\n[fold {fold}/{len(ranked)}] test={tp} val={vp}", flush=True)
            for ms in HOR_MS:
                res[ms][tp] = report(train_eval_sal(tr, va, te, ms // int(DT * 1000)), ms)
        print("\n==== LOPO saliency ablation (mean +/- std over participants) ====")
        for ms in HOR_MS:
            v = np.array(list(res[ms].values())); w, n = v[:, 0], v[:, 1]
            print(f"  +{ms:3d}ms  with {w.mean():.2f}+/-{w.std():.2f}  no {n.mean():.2f}+/-{n.std():.2f}  "
                  f"gain {(100 * (n - w) / n).mean():+.1f}%  (saliency helps in {int((w < n).sum())}/{len(w)})")
    else:
        tp = test_p or ranked[0]; vp = val_p or next(p for p in ranked if p != tp)
        tr, va, te = v2.split_by(loaded, groups, tp, vp)
        print(f"single split: test={tp}  val={vp}  train={len(parts) - 2} participants")
        for ms in HOR_MS:
            report(train_eval_sal(tr, va, te, ms // int(DT * 1000)), ms)


if __name__ == "__main__":
    main()

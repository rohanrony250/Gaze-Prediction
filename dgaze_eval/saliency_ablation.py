#!/usr/bin/env python3
# saliency_ablation.py
# Question (supervisor): does saliency help MORE at longer prediction horizons?
# On the AUTHORS' DGaze dataset (which ships precomputed saliency), for each horizon
# train two identical models on the same data/split/recipe and compare:
#     WITH saliency : DGaze_ET with the real saliency input
#     WITHOUT       : the SAME DGaze_ET architecture with the saliency input ZEROED
# Using one architecture for both arms (only the saliency values change) holds model
# capacity fixed, so the gap isolates saliency's *information*, not extra parameters.
# Both arms are seed-matched (identical init + batch order) and averaged over SEEDS.
# Target = future fixation (cols 0-1).
#
# Data: ~/Desktop/TCD/Research/dataset/DGaze_<H>.zip, rows of 1804 cols (time-descending):
#     0-1   future fixation (label)
#     2-651 gaze(2)+headvel(2)+nearest-3-objects(3x3) x 50  (650, the no-saliency input)
#     652-1803 saliency maps 2x24x24 (1152)
# Train/test split is file(session)-level (no within-session leakage); not the authors'
# scene split (scene labels aren't in these zips) - fine for an ablation, since both arms
# share the identical split.
#
#   python3 saliency_ablation.py 300 --check        # load + print shapes, no training
#   python3 saliency_ablation.py 150 300 450 600    # one or more horizons (ms)

import sys, os, zipfile, gc
import numpy as np

DATADIR = "/Users/rohanrony/Desktop/TCD/Research/dataset"
DGAZE = "/Users/rohanrony/Desktop/TCD/Research/DGaze-master/DGaze"
sys.path.insert(0, DGAZE)
import torch
import torch.nn as nn
from models.DGazeModels import DGaze_ET          # one architecture for both arms (capacity-matched)
from models import weight_init

torch.manual_seed(0); np.random.seed(0)
DEV = torch.device("mps" if torch.backends.mps.is_available()
                   else ("cuda" if torch.cuda.is_available() else "cpu"))

SEQLEN, SEQF, SALW, SALN = 50, 13, 24, 2
SEQSIZE = SEQLEN * SEQF                  # 650  (gaze/head/object sequence)
SALSIZE = SALW * SALW * SALN             # 1152 (saliency)
NF_FULL = SEQSIZE + SALSIZE              # 1802 (with-saliency input)
EPOCHS, BATCH, LR, LRMIN = 40, 1024, 1e-3, 1e-5
ROW_STRIDE = 4   # keep every Nth row. The data is 100 Hz heavily-overlapping windows, so
                 # 1-in-4 (~200k rows) drops near-duplicates and keeps the array ~1.5 GB. Set 1 for all rows.
SEEDS = (0, 1, 2)   # average over seeds (the saliency gap may be small); both arms share each seed.


def _read_txt(fobj):
    # delim_whitespace -> pandas C engine: fast on ~10 GB, and trims leading/trailing
    # whitespace (so no silent leading-empty column shifting every field by one).
    try:
        import pandas as pd, warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # delim_whitespace deprecation notice (pandas 2.x)
            return pd.read_csv(fobj, delim_whitespace=True, header=None, dtype=np.float32).values
    except ImportError:
        return np.loadtxt((ln.decode() for ln in fobj), dtype=np.float32)


def load_horizon(h):
    """Return rows (N, 1804 float32) and per-row file id; rows subsampled by ROW_STRIDE,
    cached to .npy after the first parse (cache key includes the stride)."""
    crow = f"{DATADIR}/_cache_DGaze_{h}_s{ROW_STRIDE}_rows.npy"
    cfid = f"{DATADIR}/_cache_DGaze_{h}_s{ROW_STRIDE}_fid.npy"
    if os.path.exists(crow):
        return np.load(crow), np.load(cfid)
    zf = zipfile.ZipFile(f"{DATADIR}/DGaze_{h}.zip")
    names = sorted(n for n in zf.namelist()
                   if n.endswith(".txt") and "filelist" not in os.path.basename(n))
    print(f"  parsing {len(names)} raw files (stride {ROW_STRIDE}; slow first time, then cached)...", flush=True)
    arrs, fids = [], []
    for i, name in enumerate(names):
        with zf.open(name) as f:
            a = _read_txt(f)
        assert a.shape[1] == 1804, (
            f"{os.path.basename(name)}: parsed {a.shape[1]} cols, expected 1804 "
            f"-> parser/format mismatch, NOT safe to slice")
        if ROW_STRIDE > 1:
            a = a[::ROW_STRIDE]
        a = np.ascontiguousarray(a, dtype=np.float32)     # drop the full-file backing after striding
        arrs.append(a); fids.append(np.full(len(a), i, dtype=np.int32))
        print(f"    [{i+1}/{len(names)}] {os.path.basename(name)[-30:]} -> {a.shape}", flush=True)
    rows = np.vstack(arrs); fid = np.concatenate(fids)
    np.save(crow, rows); np.save(cfid, fid)
    return rows, fid


def euclid(pred, Y):
    return float(np.sqrt(((pred - Y) ** 2).sum(1)).mean())


def predict(model, X):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            out.append(model(torch.from_numpy(X[i:i+8192]).float().to(DEV)).cpu().numpy())
    return np.vstack(out)


def train_arm(tag, make_model, Xtr, Ytr, Xva, Yva, Xte, Yte, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_model(); model.apply(weight_init); model = model.to(DEV)   # init on CPU (seeded), then move
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LRMIN)
    crit = nn.L1Loss()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(Xtr).float(), torch.from_numpy(Ytr).float())
    g = torch.Generator(); g.manual_seed(seed)                              # identical shuffle order per seed
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True, generator=g)
    best = {"va": 1e18, "te": 1e18, "ep": 0}
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEV), yb.to(DEV); opt.zero_grad()
            loss = crit(model(xb), yb); loss.backward(); opt.step()
        sched.step()
        va = euclid(predict(model, Xva), Yva)
        if va < best["va"]:
            best = {"va": va, "te": euclid(predict(model, Xte), Yte), "ep": ep + 1}
    print(f"      seed {seed} {tag:8s}: test={best['te']:.3f}  (best val @ ep {best['ep']})", flush=True)
    return best["te"]


def run_horizon(h, check=False):
    print(f"\n=== horizon +{h} ms ===", flush=True)
    rows, fid = load_horizon(h)
    te_m = (fid % 5 == 0); va_m = (fid % 5 == 1); tr_m = ~(te_m | va_m)
    Y = np.ascontiguousarray(rows[:, 0:2], dtype=np.float32)
    Xfull = rows[:, 2:2 + NF_FULL]            # seq + saliency (1802); view of rows
    print(f"  rows={len(rows):,}  cols={rows.shape[1]}  files={fid.max()+1}  "
          f"train={tr_m.sum():,} val={va_m.sum():,} test={te_m.sum():,}")
    if check:
        sal = Xfull[:, SEQSIZE:]
        print(f"  Xfull={Xfull.shape}  label range=({Y.min():.1f},{Y.max():.1f})")
        print(f"  saliency block: min={sal.min():.2f} max={sal.max():.2f} mean={sal.mean():.3f}  "
              f"(expect 0..~1) -> {'OK looks like saliency' if 0 <= sal.min() and sal.max() <= 2 else 'CHECK'}")
        return None

    # standardise on TRAIN stats; the no-saliency arm reuses the identical standardised seq
    m, s = Xfull[tr_m].mean(0), Xfull[tr_m].std(0); s[s < 1e-6] = 1.0
    Xf = ((Xfull - m) / s).astype(np.float32)         # standardised seq+saliency (1802)
    del rows, fid, Xfull; gc.collect()                # free the big raw array before training
    assert Xf.shape[1] == NF_FULL

    def zsal(Xsub):                       # Xsub is a fresh boolean-indexed copy; zero its saliency block in place
        Xsub[:, SEQSIZE:] = 0.0
        return Xsub
    mk = lambda: DGaze_ET(SEQLEN, SEQF, SALW, SALN, 2, 0.5)   # SAME architecture for both arms

    sal_e, no_e, gains = [], [], []
    for seed in SEEDS:
        print(f"    -- seed {seed} --", flush=True)
        te_s = train_arm("+sal", mk, Xf[tr_m], Y[tr_m], Xf[va_m], Y[va_m], Xf[te_m], Y[te_m], seed)
        te_n = train_arm("zero-sal", mk, zsal(Xf[tr_m]), Y[tr_m], zsal(Xf[va_m]), Y[va_m],
                         zsal(Xf[te_m]), Y[te_m], seed)
        sal_e.append(te_s); no_e.append(te_n); gains.append(100.0 * (te_n - te_s) / te_n)
    sal_e, no_e, gains = np.array(sal_e), np.array(no_e), np.array(gains)
    print(f"  +{h}ms RESULT over {len(SEEDS)} seeds  (DGaze_ET; no-sal = same model, saliency zeroed)")
    print(f"     with-saliency test = {sal_e.mean():.3f} ± {sal_e.std():.3f}")
    print(f"     no-saliency   test = {no_e.mean():.3f} ± {no_e.std():.3f}")
    print(f"     saliency gain      = {gains.mean():+.1f}% ± {gains.std():.1f}%   "
          f"(+ = saliency helps; positive in {int((gains > 0).sum())}/{len(SEEDS)} seeds)")
    res = dict(h=h, sal=float(sal_e.mean()), nosal=float(no_e.mean()),
               gain=float(gains.mean()), gstd=float(gains.std()))
    del Xf, Y; gc.collect()                           # free before the next horizon loads
    return res


def main():
    args = sys.argv[1:]
    check = "--check" in args
    hs = [int(a) for a in args if a.isdigit()]
    if not hs:
        print("usage: python3 saliency_ablation.py <horizon_ms ...> [--check]   e.g. 150 300 450 600")
        return
    print(f"device={DEV}  epochs={EPOCHS} batch={BATCH} seeds={SEEDS}   "
          f"both arms = DGaze_ET (no-sal = saliency zeroed, capacity-matched)")
    res = [r for h in hs if (r := run_horizon(h, check)) is not None]
    if len(res) > 1:
        print("\n==== saliency gain vs horizon (mean over seeds) ====")
        print(f"  {'horizon':>8} {'with-sal':>9} {'no-sal':>8} {'gain':>13}")
        for r in res:
            print(f"  {r['h']:>5} ms {r['sal']:>9.3f} {r['nosal']:>8.3f} {r['gain']:>+8.1f}±{r['gstd']:.1f}%")
        print("  -> supervisor's hypothesis holds if the gain GROWS with horizon")


if __name__ == "__main__":
    main()

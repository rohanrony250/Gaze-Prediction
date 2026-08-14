#!/usr/bin/env python3
# temporal_saliency_eval.py
# Supervisor's question: does a saliency map help MORE when it's fresh, and less as it goes stale?
#
# DGaze recomputes saliency only every 250 ms (key frames) and REUSES the most recent map in between,
# while head/object motion updates every frame. So at any given sample the "current" saliency map has
# an AGE of 0..~250 ms. This script tests whether prediction accuracy depends on that age, and whether
# the dependence grows with the prediction horizon.
#
# Method (reuses saliency_ablation.py's data, model and recipe verbatim, so it stays capacity-matched):
#   1. Per horizon, train two SEED-MATCHED models from scratch:
#        WITH  = DGaze_ET with real saliency
#        NO    = the SAME arch with the saliency input zeroed (capacity-matched "motion-only")
#   2. For every TEST row, reconstruct the saliency age = rows since the current map (map 0) last
#      changed. Maps repeat between 250 ms key frames; the stride-4 cache => 40 ms/row resolution.
#   3. Stratify per-row error by age. The clean signal is the SALIENCY BENEFIT:
#        benefit(age) = err_NO(age) - err_WITH(age)
#      The motion-only model cannot depend on saliency age, so any age-trend in the benefit is due to
#      saliency FRESHNESS. Hypothesis holds if benefit is largest at age~0 and shrinks toward 250 ms,
#      more steeply at long horizons (=> a negative benefit-vs-age slope).
#   4. Motion control: also report the benefit within head-still vs head-moving buckets, because fast
#      motion makes a held map stale-in-content faster AND makes gaze harder to predict -- we must not
#      attribute motion difficulty to saliency staleness.
#
#   python3 temporal_saliency_eval.py 150 300 450 600          # all horizons (uses cached data)
#   python3 temporal_saliency_eval.py 600 --seeds 1            # quick single-seed look at 600 ms
#   options: <horizon_ms ...>  --seeds N (default 3)  --headmove-thresh D (deg/s, default 20)

import sys, os, gc, copy, datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import saliency_ablation as sa          # reuse loader, model, recipe, constants (capacity-matched)
import torch
import torch.nn as nn

SEQSIZE = sa.SEQSIZE                     # 650  (motion sequence block)
NF_FULL = sa.NF_FULL                     # 1802 (motion + saliency)
DEV     = sa.DEV
SAL0    = 2 + SEQSIZE                    # first saliency col in the raw 1804-wide row (=652)
MAP     = sa.SALW * sa.SALW              # 576  (one 24x24 saliency map)
AGE_MS_PER_ROW = sa.ROW_STRIDE * 10      # 100 Hz data, stride-4 => 40 ms per cached row


def opt(args, name, default):
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else default


def saliency_age_rows(rows, fid):
    """Rows since the current saliency map (map 0) last changed, reset at each session boundary.
    age * AGE_MS_PER_ROW = time (ms) since the last 250 ms key-frame refresh."""
    m0 = rows[:, SAL0:SAL0 + MAP]
    changed = np.ones(len(rows), dtype=bool)
    same_file = fid[1:] == fid[:-1]
    same_map  = np.all(m0[1:] == m0[:-1], axis=1)
    changed[1:] = ~(same_file & same_map)        # a map change OR a new session restarts the clock
    age = np.zeros(len(rows), dtype=np.int32)
    for i in range(1, len(rows)):
        age[i] = 0 if changed[i] else age[i - 1] + 1
    return age


def head_speed(rows):
    """Head angular speed (deg/s) at the current (most-recent) timestep: cols 4,5 of the raw row."""
    return np.hypot(rows[:, 4], rows[:, 5])


def train_model(Xtr, Ytr, Xva, Yva, use_sal, seed):
    """Train one DGaze_ET from scratch (best-val checkpoint), identical recipe to saliency_ablation."""
    torch.manual_seed(seed); np.random.seed(seed)
    if not use_sal:                              # zero saliency in TRAINING (and val) => motion-only
        Xtr = Xtr.copy(); Xtr[:, SEQSIZE:] = 0.0
        Xva = Xva.copy(); Xva[:, SEQSIZE:] = 0.0
    model = sa.DGaze_ET(sa.SEQLEN, sa.SEQF, sa.SALW, sa.SALN, 2, 0.5)
    model.apply(sa.weight_init); model = model.to(DEV)
    o = torch.optim.Adam(model.parameters(), lr=sa.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=sa.EPOCHS, eta_min=sa.LRMIN)
    crit = nn.L1Loss()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(Xtr).float(), torch.from_numpy(Ytr).float())
    g = torch.Generator(); g.manual_seed(seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=sa.BATCH, shuffle=True, drop_last=True, generator=g)
    best_va, best_state = 1e18, None
    for ep in range(sa.EPOCHS):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEV), yb.to(DEV); o.zero_grad()
            loss = crit(model(xb), yb); loss.backward(); o.step()
        sched.step()
        va = sa.euclid(sa.predict(model, Xva), Yva)
        if va < best_va:
            best_va, best_state = va, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model


def per_row_error(model, X, Y):
    pred = sa.predict(model, X)
    return np.sqrt(((pred - Y) ** 2).sum(1))     # per-row angular error (deg)


def stratify(label, age_b, err_with, err_no, maxbin):
    """Print err/benefit per age bin for the given row subset; return (age_ms[], benefit[]) for the plot."""
    print(f"    -- {label} (n={len(age_b):,}) --", flush=True)
    print(f"       {'age(ms)':>8} {'n':>8} {'err_sal':>8} {'err_no':>8} {'benefit':>9} {'benefit%':>9}")
    ages, bens, ns = [], [], []
    for b in range(maxbin + 1):
        mk = age_b == b
        n = int(mk.sum())
        if n == 0:
            continue
        ew, en = err_with[mk].mean(), err_no[mk].mean()
        bn = en - ew                              # + => saliency helps at this age
        ms = b * AGE_MS_PER_ROW
        print(f"       {ms:>8} {n:>8} {ew:>8.3f} {en:>8.3f} {bn:>+9.4f} {100*bn/en:>+8.2f}%")
        ages.append(ms); bens.append(bn); ns.append(n)
    if len(ages) >= 2:
        a, bp, w = np.array(ages, float), np.array(bens), np.array(ns, float)
        slope = np.polyfit(a, bp, 1, w=w)[0] * 100.0   # deg per 100 ms
        verdict = "FRESH helps more (hypothesis holds)" if slope < 0 else "no fresh-advantage / opposite"
        print(f"       -> benefit slope = {slope:+.4f} deg/100ms   [{verdict}]")
    return np.array(ages, float), np.array(bens)


def run_horizon(h, seeds, thr):
    print(f"\n=== horizon +{h} ms ===", flush=True)
    rows, fid = sa.load_horizon(h)
    te_m = (fid % 5 == 0); va_m = (fid % 5 == 1); tr_m = ~(te_m | va_m)
    Y = np.ascontiguousarray(rows[:, 0:2], np.float32)
    age  = saliency_age_rows(rows, fid)           # temporal metadata from RAW rows, pre-standardisation
    hspd = head_speed(rows)
    Xfull = rows[:, 2:2 + NF_FULL]
    m, s = Xfull[tr_m].mean(0), Xfull[tr_m].std(0); s[s < 1e-6] = 1.0
    Xf = ((Xfull - m) / s).astype(np.float32)
    del rows, Xfull; gc.collect()

    Xtr, Ytr = Xf[tr_m], Y[tr_m]
    Xva, Yva = Xf[va_m], Y[va_m]
    Xte, Yte = Xf[te_m], Y[te_m]
    del Xf; gc.collect()                          # free the big standardised array; splits are copies
    age_te, hspd_te = age[te_m], hspd[te_m]
    Xte_no = Xte.copy(); Xte_no[:, SEQSIZE:] = 0.0   # motion-only model sees zeroed saliency at test too

    print(f"  train={tr_m.sum():,} val={va_m.sum():,} test={te_m.sum():,}   "
          f"test head-moving(>{thr}dps)={int((hspd_te>thr).sum()):,}", flush=True)

    err_with = np.zeros(len(Xte)); err_no = np.zeros(len(Xte))
    for seed in seeds:
        print(f"  -- seed {seed}: training WITH-sal + motion-only --", flush=True)
        mw = train_model(Xtr, Ytr, Xva, Yva, True,  seed)
        mn = train_model(Xtr, Ytr, Xva, Yva, False, seed)
        err_with += per_row_error(mw, Xte,    Yte)
        err_no   += per_row_error(mn, Xte_no, Yte)
        del mw, mn; gc.collect()
    err_with /= len(seeds); err_no /= len(seeds)

    maxbin = int(np.ceil(260 / AGE_MS_PER_ROW))
    age_b = np.clip(age_te, 0, maxbin)
    print(f"  +{h}ms  mean err: with-sal={err_with.mean():.3f}  motion-only={err_no.mean():.3f}  "
          f"benefit={err_no.mean()-err_with.mean():+.4f} deg")
    overall = stratify("ALL frames", age_b, err_with, err_no, maxbin)
    still = hspd_te <= thr
    stratify("head-STILL", age_b[still], err_with[still], err_no[still], maxbin)
    stratify("head-MOVING", age_b[~still], err_with[~still], err_no[~still], maxbin)
    del Xtr, Xva, Xte, Xte_no; gc.collect()
    return overall


def save_plot(curves, fname):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 5))
    for h, (a, b) in curves.items():
        if len(a):
            plt.plot(a, b, marker="o", label=f"+{h} ms")
    plt.axhline(0, color="gray", lw=0.8, ls="--")
    plt.xlabel("saliency map age  (ms since last 250 ms refresh)")
    plt.ylabel("saliency benefit  (motion-only err − with-sal err, deg)\n+ = saliency helps")
    plt.title("Does saliency help more when the map is fresh?")
    plt.legend(title="horizon"); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(fname, dpi=130); plt.close()


def main():
    args = sys.argv[1:]
    # parse positionally so an option VALUE (e.g. the "1" in "--seeds 1") isn't mistaken for a horizon
    hs, seeds_n, thr = [], 3, 20.0
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--seeds" and i + 1 < len(args):
            seeds_n = int(args[i + 1]); i += 2
        elif a == "--headmove-thresh" and i + 1 < len(args):
            thr = float(args[i + 1]); i += 2
        elif a.isdigit():
            hs.append(int(a)); i += 1
        else:
            i += 1
    seeds = tuple(range(seeds_n))
    if not hs:
        print("usage: python3 temporal_saliency_eval.py <horizon_ms ...> [--seeds N] [--headmove-thresh D]")
        return
    print(f"device={DEV}  seeds={seeds}  head-move thresh={thr} dps   "
          f"(saliency_ablation recipe: DGaze_ET, epochs={sa.EPOCHS}, batch={sa.BATCH})")
    curves = {}
    for h in hs:
        curves[h] = run_horizon(h, seeds, thr)
    ts = datetime.datetime.now().strftime("%m%d_%H%M")
    out = os.path.join(HERE, f"temporal_saliency_{ts}.png")
    save_plot(curves, out)
    print("\n==== summary: saliency benefit vs map age ====")
    print("  hypothesis holds where the benefit slope is negative (fresh > stale), esp. at long horizons")
    print(f"  plot -> {out}")


if __name__ == "__main__":
    main()

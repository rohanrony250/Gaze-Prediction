#!/usr/bin/env python3
# error_distribution.py
# Supervisor: "check how the error is DISTRIBUTED, not just mean/variance." Characterises the per-frame
# gaze-prediction error on the 16-participant LOPO (the validated v2 model - the same set Phase 6 uses):
# percentiles (p50/p90/p95/p99), histogram, CDF. Gaze error is heavily right-skewed (fixations tiny,
# saccades huge), so the median sits far below the mean, and the tail (p95/p99) is what sizes the
# foveal region in Phase 6.
#
# Pooled per-frame errors come from split_render_sim.policy_errors (reuses the v2 LOPO); the pooled
# arrays are cached to .npz so re-plotting is instant.
#
#   python3 error_distribution.py            # quick single held-out split (fast)
#   python3 error_distribution.py --lopo     # full LOPO over the 16 (cached after first run)

import sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import split_render_sim as sr

PCTS = [50, 90, 95, 99]
CACHE = os.path.join(HERE, "error_dist_lopo.npz")


def pct_summary(err):
    err = np.asarray(err)
    d = {"n": len(err), "mean": float(err.mean()), "std": float(err.std()), "median": float(np.median(err))}
    for p in PCTS:
        d[f"p{p}"] = float(np.percentile(err, p))
    return d


def save_errors(path, errs):
    np.savez_compressed(path, **{f"{ms}__{pol}": errs[ms][pol] for ms in errs for pol in errs[ms]})


def load_errors(path):
    z = np.load(path); out = {}
    for k in z.files:
        ms, pol = k.split("__"); out.setdefault(int(ms), {})[pol] = z[k]
    return out


def get_errors(lopo, ablate=False):
    cache = CACHE.replace(".npz", "_4ch.npz") if ablate else CACHE
    if ablate:
        sr.v2.ZERO_FEATS = list(sr.v2.OBJ_FEATS)     # only used if the cache is missing
        print("four-channel predictor (object features zeroed)", flush=True)
    if lopo and os.path.exists(cache):
        print(f"loading cached errors: {cache}", flush=True)
        return load_errors(cache)
    e = sr.policy_errors(lopo)
    e = {ms: {"predicted": e[ms]["predicted"], "persistence": e[ms]["persistence"]} for ms in e}
    if lopo:
        save_errors(cache, e); print(f"cached -> {cache}", flush=True)
    return e


def report(errs):
    print("\n==== per-frame prediction-error distribution (deg) - 16-participant LOPO, v2 predicted ====")
    print(f"  {'horizon':>7} {'n':>9} {'mean':>6} {'std':>6} {'median':>7}  "
          + " ".join(f"{'p'+str(p):>6}" for p in PCTS) + f"  {'mean/med':>8}")
    for ms in sorted(errs):
        s = pct_summary(errs[ms]["predicted"])
        print(f"  {ms:>4} ms {s['n']:>9,} {s['mean']:>6.2f} {s['std']:>6.2f} {s['median']:>7.2f}  "
              + " ".join(f"{s['p'+str(p)]:>6.2f}" for p in PCTS) + f"  {s['mean']/s['median']:>8.2f}")
    print("  (mean >> median + long p99 tail = right-skew from saccades; the tail is what Phase 6's region sizes on)")


COL = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7"]   # Okabe-Ito, colourblind-safe, fixed order


def plot(errs, out, xmax=40.0):
    """Ridgeline: one KDE per horizon, stacked. The horizons ARE the y-axis (colour-matched labels on the
    left); a white tick marks each median, and the median/p95 read out on the right where the tail is flat."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde
    hors = sorted(errs)
    xs = np.linspace(0, xmax, 300)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9, 1.5 * len(hors) + 1.4))
    ticks, tlabels = [], []
    for i, ms in enumerate(hors):
        e = errs[ms]["predicted"]
        y = gaussian_kde(rng.choice(e, min(30000, len(e)), replace=False))(xs)
        y = y / y.max() * 1.45                                    # per-ridge normalised height
        off = len(hors) - 1 - i                                   # top row = shortest horizon
        c = COL[i % len(COL)]
        ax.fill_between(xs, off, off + y, color=c, alpha=0.85, lw=1.0, edgecolor="white", zorder=i)
        med = float(np.median(e))
        ax.plot([med, med], [off, off + 0.5], color="white", lw=1.6, zorder=i + 0.5)     # median tick
        ax.text(xmax - 0.5, off + 0.78, f"median {med:.1f}°   p95 {np.percentile(e, 95):.0f}°",
                ha="right", va="center", fontsize=9, color="#555", zorder=i + 0.5)
        ticks.append(off + 0.12); tlabels.append(f"+{ms} ms")
    ax.set_yticks(ticks); ax.set_yticklabels(tlabels, fontsize=13, weight="bold")
    cmap = {f"+{ms} ms": COL[i % len(COL)] for i, ms in enumerate(hors)}
    for lab in ax.get_yticklabels():
        lab.set_color(cmap.get(lab.get_text(), "#333"))          # colour each label to its ridge
    ax.set_xlim(-0.8, xmax); ax.set_ylim(-0.15, len(hors) + 0.5)   # small left margin: error>=0, so the
    # mode sits at the x=0 wall (density there is 50-75% of peak) -> draw that near-vertical edge inside the frame
    ax.set_xlabel("gaze-prediction error (deg)")
    ax.set_title("Prediction-error distribution by horizon  (16-participant LOPO)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)                           # keep the labels, drop the tick marks
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout(); plt.savefig(out, dpi=140); plt.close()


def main():
    argv = sys.argv[1:]
    for a in argv:
        if a.startswith("--") and a not in ("--lopo", "--ablate-objects"):
            print(f"unknown option {a}\n  known: --lopo --ablate-objects")
            return
    lopo = "--lopo" in argv
    ablate = "--ablate-objects" in argv
    errs = get_errors(lopo, ablate)
    report(errs)
    tag = ("lopo" if lopo else "split") + ("_4ch" if ablate else "")
    out = os.path.join(HERE, f"error_distribution_{tag}.png")
    plot(errs, out)
    print(f"\nplot -> {out}", flush=True)


if __name__ == "__main__":
    main()

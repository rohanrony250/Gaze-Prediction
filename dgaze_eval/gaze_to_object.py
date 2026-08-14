#!/usr/bin/env python3
# Maps the logged EYE-gaze to the looked-at animal, per frame, for analysis.
#
# For every valid frame: recompute the head-local gaze angle rectilinearly from
# gaze_fwd + head quaternion (same convention as the logged object angles), find
# the nearest of the 3 logged objects; if it's within THRESHOLD degrees it's the
# looked-at animal, else "background". Reports object-coupled-gaze %, dwell time
# per species, and (with --write) a per-frame labelled CSV.
#
# Defaults to the curated dataset folder (no args needed).
#   python3 gaze_to_object.py [globs...] [--threshold 5] [--write]

import argparse
import glob
import math
import os
import re
from collections import Counter

import numpy as np

DEFAULT = "~/Desktop/headset_data/dataset/*.csv"


def qrot(qx, qy, qz, qw, vx, vy, vz):
    tx = 2 * (qy * vz - qz * vy); ty = 2 * (qz * vx - qx * vz); tz = 2 * (qx * vy - qy * vx)
    return (vx + qw * tx + qy * tz - qz * ty,
            vy + qw * ty + qz * tx - qx * tz,
            vz + qw * tz + qx * ty - qy * tx)


def species(name):
    n = re.sub(r"\(clone\)", "", str(name), flags=re.I)
    n = re.sub(r"_v\d+", "", n)
    n = re.sub(r"_prefab", "", n, flags=re.I)
    n = re.sub(r"\s*\(\d+\)", "", n)
    n = re.sub(r"_\d+$", "", n)
    n = n.replace("_", " ").strip()
    return n or "?"


def analyze(path, thr):
    r = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8", invalid_raise=False)

    def c(k):
        return r[k].astype(np.float64)
    qx, qy, qz, qw = c("head_qx"), c("head_qy"), c("head_qz"), c("head_qw")
    fx, fy, fz = c("gaze_fwd_x"), c("gaze_fwd_y"), c("gaze_fwd_z")
    n = len(r)

    glx, gly, glz = qrot(-qx, -qy, -qz, qw, fx, fy, fz)            # gaze in head frame
    gax = np.degrees(np.arctan2(glx, glz))                        # rectilinear angles
    gay = np.degrees(np.arctan2(gly, glz))
    keep = (c("gaze_valid") > 0.5) & np.isfinite(gax) & np.isfinite(gay) & (glz > 0.05)

    # nearest of the 3 logged objects, per frame
    best_off = np.full(n, 1e9)
    best_k = np.zeros(n, int)
    for k in (1, 2, 3):
        ax, ay, d = c(f"obj{k}_angX"), c(f"obj{k}_angY"), c(f"obj{k}_dist")
        off = np.sqrt((gax - ax) ** 2 + (gay - ay) ** 2)
        better = (d != 0.0) & (off < best_off)
        best_off = np.where(better, off, best_off)
        best_k = np.where(better, k, best_k)

    on_obj = keep & (best_k > 0) & (best_off <= thr)              # eyes on a tracked animal
    names = np.array(["background"] * n, dtype=object)
    objnames = {k: np.array([str(x) for x in r[f"obj{k}_name"]], dtype=object) for k in (1, 2, 3)}
    for k in (1, 2, 3):
        m = on_obj & (best_k == k)
        names[m] = objnames[k][m]

    t = c("t_ms")
    dt = (np.nanmax(t) - np.nanmin(t)) / max(1, np.isfinite(t).sum() - 1) / 1000.0
    spec = Counter(species(x) for x in names[on_obj])

    # object-coupled % at a few thresholds, for context
    pct = {th: 100.0 * np.mean((keep & (best_k > 0) & (best_off <= th))[keep]) for th in (3, 5, 10)}

    return dict(path=path, n=n, dt=dt, nvalid=int(keep.sum()), non=int(on_obj.sum()),
                pct=pct, spec=spec, names=names, best_off=best_off, on_obj=on_obj,
                gax=gax, gay=gay, t=t, raw=r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("globs", nargs="*", default=[DEFAULT])
    ap.add_argument("--threshold", type=float, default=5.0, help="deg; gaze within this of an object = 'looking at it'")
    ap.add_argument("--write", action="store_true", help="write a per-frame labelled CSV per session")
    args = ap.parse_args()

    files = []
    for p in args.globs:
        files += glob.glob(os.path.expanduser(p), recursive=True)
    files = sorted(set(files))
    if not files:
        print("no files matched", args.globs); return

    thr = args.threshold
    print("=" * 92)
    print(f"Gaze -> looked-at object   (threshold = {thr:.0f} deg, primary)")
    print("=" * 92)
    print(f"{'session':<16}{'valid_s':>8}{'on-obj%@3':>10}{'@5':>7}{'@10':>7}   per-species looking time (s) @{thr:.0f} deg")
    print("-" * 92)

    agg_spec = Counter()
    tot_valid = tot_on = 0
    agg_dt = []
    for f in files:
        a = analyze(f, thr)
        tag = re.search(r"_(\d{6})_", os.path.basename(f))
        tag = tag.group(1) if tag else os.path.basename(f)[:12]
        valid_s = a["nvalid"] * a["dt"]
        sptxt = ", ".join(f"{s} {round(cnt * a['dt'])}" for s, cnt in a["spec"].most_common(4))
        print(f"{tag:<16}{valid_s:>8.0f}{a['pct'][3]:>9.0f}%{a['pct'][5]:>6.0f}%{a['pct'][10]:>6.0f}%   {sptxt}")
        for s, cnt in a["spec"].items():
            agg_spec[s] += cnt * a["dt"]
        tot_valid += a["nvalid"]; tot_on += a["non"]; agg_dt.append(a["dt"])

        if args.write:
            out = os.path.join(os.path.dirname(f), "labelled_" + os.path.basename(f))
            with open(out, "w") as fh:
                fh.write("t_ms,gaze_angX,gaze_angY,looked_at_object,look_offset_deg\n")
                for i in range(a["n"]):
                    nm = a["names"][i] if a["on_obj"][i] else "background"
                    off = a["best_off"][i] if a["on_obj"][i] else ""
                    fh.write(f"{a['t'][i]:.1f},{a['gax'][i]:.2f},{a['gay'][i]:.2f},{nm},{off if off=='' else f'{off:.2f}'}\n")

    print("-" * 92)
    overall = 100.0 * tot_on / max(1, tot_valid)
    print(f"{'COMBINED':<16}{tot_valid * np.mean(agg_dt):>8.0f}{'':>10}{overall:>6.1f}%{'':>7}   object-coupled gaze overall")
    print(f"\nPer-species total looking time @{thr:.0f} deg:")
    for s, secs in sorted(agg_spec.items(), key=lambda x: -x[1]):
        print(f"   {s:<16} {secs:6.0f} s")
    print(f"\nObject-coupled gaze (eyes on a tracked animal): {overall:.1f}% of valid frames "
          f"({tot_on/100/60:.1f} of {tot_valid/100/60:.1f} min).")
    if args.write:
        print("Wrote per-frame labelled_*.csv next to each session.")


if __name__ == "__main__":
    main()

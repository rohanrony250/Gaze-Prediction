#!/usr/bin/env python3
# Quality-control summary for a set of GazeDataLogger CSV sessions.
# Verifies each session is clean (gaze centred = rig-frame fix live, head
# velocity not inflated) and reports regime balance + coverage for Phase 4.
#
#   python3 qc_sessions.py "~/Desktop/headset_data/**/*P003*.csv"

import sys
import glob
import math
import os
import re
import numpy as np

DT = 0.010
VEL_RANGE = 700.0


def qrot(qx, qy, qz, qw, vx, vy, vz):
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    rx = vx + qw * tx + (qy * tz - qz * ty)
    ry = vy + qw * ty + (qz * tx - qx * tz)
    rz = vz + qw * tz + (qx * ty - qy * tx)
    return rx, ry, rz


def head_vel(angle_rad):
    v = np.zeros_like(angle_rad)
    v[1:] = np.clip(np.sin(angle_rad[1:] - angle_rad[:-1]) * (180.0 / math.pi) / DT,
                    -VEL_RANGE, VEL_RANGE)
    return v


def base_species(name):
    # Horse_v5 -> Horse ; Deer_male_01 -> Deer ; strip trailing _vN/_NN/(Clone)
    n = re.sub(r"\(Clone\)", "", str(name)).strip()
    n = re.split(r"[_\s]", n)[0]
    return n


def qc(path):
    rows = np.genfromtxt(path, delimiter=",", names=True, dtype=None,
                         encoding="utf-8", invalid_raise=False)
    n_raw = rows.shape[0]

    def col(k):
        return rows[k].astype(np.float64)

    t = col("t_ms")
    qx, qy, qz, qw = col("head_qx"), col("head_qy"), col("head_qz"), col("head_qw")
    valid = col("gaze_valid")
    gfx, gfy, gfz = col("gaze_fwd_x"), col("gaze_fwd_y"), col("gaze_fwd_z")
    csv_vyaw = col("head_vyaw_dps")
    keep = np.isfinite(t) & np.isfinite(qx) & np.isfinite(qw) & np.isfinite(gfx)
    t = (t[keep] - t[keep][0]) / 1000.0
    o = np.argsort(t, kind="stable")
    t = t[o]

    def s(a):
        return a[keep][o]
    qx, qy, qz, qw = s(qx), s(qy), s(qz), s(qw)
    valid, gfx, gfy, gfz, csv_vyaw = s(valid), s(gfx), s(gfy), s(gfz), s(csv_vyaw)

    # resample to 10ms
    grid = np.arange(t[0], t[-1], DT)

    def ip(c):
        return np.interp(grid, t, c)
    gqx, gqy, gqz, gqw = ip(qx), ip(qy), ip(qz), ip(qw)
    nrm = np.sqrt(gqx**2 + gqy**2 + gqz**2 + gqw**2)
    nrm[nrm < 1e-9] = 1.0
    gqx, gqy, gqz, gqw = gqx / nrm, gqy / nrm, gqz / nrm, gqw / nrm

    # head velocity (recomputed, reliable)
    fx = 2.0 * (gqx * gqz + gqw * gqy)
    fy = 2.0 * (gqy * gqz - gqw * gqx)
    fz = 1.0 - 2.0 * (gqx * gqx + gqy * gqy)
    lon = np.arctan2(fx, fz)
    lat = np.arctan2(fy, np.sqrt(fx**2 + fz**2))
    vyaw, vpitch = head_vel(lon), head_vel(lat)
    speed = np.sqrt(vyaw**2 + vpitch**2)

    # head-local gaze (gaze_fwd is world-frame post-fix)
    vm = ip(valid) > 0.999
    glx, gly, glz = qrot(-gqx, -gqy, -gqz, gqw, ip(gfx), ip(gfy), ip(gfz))
    gaze_yaw = np.degrees(np.arctan2(glx, glz))
    gaze_pitch = np.degrees(np.arctan2(gly, glz))
    ok = vm & (glz > 0.05)

    # object presence + species
    o1d = ip(s(col("obj1_dist")))
    present = o1d != 0.0
    species = set()
    for c in ("obj1_name", "obj2_name", "obj3_name"):
        for nm in np.unique(rows[c][keep].astype(str)):
            b = base_species(nm)
            if b and b.lower() not in ("none", "nan", ""):
                species.add(b)

    return {
        "n_raw": n_raw, "n_grid": grid.shape[0], "dur": t[-1] - t[0],
        "valid": 100.0 * (ip(valid) > 0.999).mean(),
        "gaze_yaw_mean": np.nanmean(gaze_yaw[ok]),
        "gaze_yaw_absmean": np.nanmean(np.abs(gaze_yaw[ok])),
        "gaze_pitch_std": np.nanstd(gaze_pitch[ok]),
        "head_yaw_vstd": vyaw.std(), "head_pitch_vstd": vpitch.std(),
        "csv_vyaw_ratio": csv_vyaw.std() / max(vyaw.std(), 1e-6),
        "objpct": 100.0 * present.mean(),
        "hmovpct": 100.0 * (speed > 20.0).mean(),
        "species": species,
    }


def flag(cond_ok):
    return "ok " if cond_ok else "!! "


def main():
    pats = sys.argv[1:] or ["~/Desktop/headset_data/dataset/*.csv"]
    files = []
    for p in pats:
        files += glob.glob(os.path.expanduser(p), recursive=True)
    files = sorted(set(files))
    if not files:
        print("no files matched", pats)
        return

    print("=" * 100)
    print(f"Session QC  ({len(files)} files)")
    print("=" * 100)
    hdr = (f"{'session':<16}{'rows':>7}{'dur_s':>7}{'valid%':>7}"
           f"{'gazeYaw|avg|':>13}{'pitchSD':>8}{'obj%':>6}{'hmov%':>7}{'gazeOK':>7}")
    print(hdr)
    print("-" * 100)
    agg = {"dur": 0.0, "n": 0, "species": set(),
           "valid": [], "obj": [], "hmov": [], "yawabs": [], "pitchsd": []}
    for f in files:
        try:
            r = qc(f)
        except Exception as e:
            print(f"{os.path.basename(f)[10:23]:<16}  ERROR: {e}")
            continue
        tag = re.search(r"_(\d{6})_", os.path.basename(f))
        tag = tag.group(1) if tag else os.path.basename(f)[:13]
        # gaze centred? |mean yaw|<15 deg means rig-frame fix is live for this file
        gaze_clean = abs(r["gaze_yaw_mean"]) < 15.0
        print(f"{tag:<16}{r['n_grid']:>7}{r['dur']:>7.0f}{r['valid']:>7.1f}"
              f"{r['gaze_yaw_absmean']:>10.1f}{'  '}{r['gaze_pitch_std']:>8.1f}"
              f"{r['objpct']:>6.0f}{r['hmovpct']:>7.0f}{'   '+flag(gaze_clean):>7}")
        agg["dur"] += r["dur"]
        agg["n"] += r["n_grid"]
        agg["species"] |= r["species"]
        agg["valid"].append(r["valid"])
        agg["obj"].append(r["objpct"])
        agg["hmov"].append(r["hmovpct"])
        agg["yawabs"].append(r["gaze_yaw_absmean"])
        agg["pitchsd"].append(r["gaze_pitch_std"])
        if r["csv_vyaw_ratio"] > 3.0:
            print(f"{'':16}   !! head_vyaw inflated x{r['csv_vyaw_ratio']:.1f} "
                  f"(pre-headvel-fix build)")
    print("-" * 100)
    print(f"{'COMBINED':<16}{agg['n']:>7}{agg['dur']:>7.0f}"
          f"{np.mean(agg['valid']):>7.1f}{np.mean(agg['yawabs']):>10.1f}  "
          f"{np.mean(agg['pitchsd']):>8.1f}{np.mean(agg['obj']):>6.0f}"
          f"{np.mean(agg['hmov']):>7.0f}")
    print(f"\nTotal: {agg['dur']/60:.1f} min, ~{agg['n']:,} samples @100Hz")
    print(f"Species seen ({len(agg['species'])}): {', '.join(sorted(agg['species']))}")
    print("\nGates: valid>95  |gazeYaw avg|<15 (fix live)  obj>70  hmov>=35  "
          "pitchSD>6 (vertical gaze)")


if __name__ == "__main__":
    main()

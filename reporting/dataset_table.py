#!/usr/bin/env python3
"""Emit the LaTeX rows for the dataset table (Chapter 5) straight from the CSVs.

The 16 no-saliency participants are the sessions WITHOUT a saliency .npz; the 12
frame-enabled participants are the ones with one. Numbers are never typed by hand.

    python3 dataset_table.py            # -> chapters/generated/dataset_rows.tex + summary
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "dgaze_eval"))
import qc_sessions as qcs  # noqa: E402
import retrain_dgaze_v2 as v2  # noqa: E402
sys.path.insert(0, HERE)
import texgen  # noqa: E402

HEADSET = os.path.expanduser("~/Desktop/headset_data")
OUT = os.path.join(HERE, "..", "chapters", "generated")


def frame_enabled(csv):
    """A session is frame-enabled iff build_saliency.py produced a map file for it."""
    stem = os.path.basename(csv).replace(".csv", "")
    return os.path.exists(f"{HEADSET}/saliency_{stem}.npz")


def summarise(csvs):
    """Per-session QC rows plus the aggregate footer, as plain dicts."""
    rows = []
    for c in sorted(csvs, key=v2.participant_of):
        r = qcs.qc(c)
        r["pid"] = v2.participant_of(c)
        rows.append(r)
    agg = {
        "n": len(rows),
        "samples": sum(r["n_grid"] for r in rows),
        "minutes": sum(r["dur"] for r in rows) / 60.0,
        "valid": float(np.mean([r["valid"] for r in rows])),
        "obj": float(np.mean([r["objpct"] for r in rows])),
        "hmov": float(np.mean([r["hmovpct"] for r in rows])),
        "min_valid": float(min(r["valid"] for r in rows)),
    }
    return rows, agg


def latex_rows(rows):
    return "\n".join(
        f"{r['pid']} & {r['n_grid']:,} & {r['dur']:.0f} & {r['valid']:.1f} & "
        f"{r['objpct']:.0f} & {r['hmovpct']:.0f} \\\\".replace(",", "{,}")
        for r in rows
    )


def main():
    csvs = sorted(glob.glob(f"{HEADSET}/dataset/*.csv"))
    main_set = [c for c in csvs if not frame_enabled(c)]
    sal_set = [c for c in csvs if frame_enabled(c)]
    os.makedirs(OUT, exist_ok=True)

    for name, files in (("dataset_rows", main_set), ("saliency_rows", sal_set)):
        rows, agg = summarise(files)
        texgen.write(name, latex_rows(rows))
        print(f"{name}: {agg['n']} participants  {agg['samples']:,} samples  "
              f"{agg['minutes']:.1f} min  valid {agg['valid']:.1f}% (min {agg['min_valid']:.1f}%)  "
              f"obj {agg['obj']:.0f}%  head-moving {agg['hmov']:.0f}%")
        texgen.write(f"{name}_agg",
                     (f"\\textbf{{Total ({agg['n']})}} & \\textbf{{{agg['samples']:,}}} & "
                      f"\\textbf{{{agg['minutes'] * 60:.0f}}} & \\textbf{{{agg['valid']:.1f}}} & "
                      f"\\textbf{{{agg['obj']:.0f}}} & \\textbf{{{agg['hmov']:.0f}}} \\\\")
                     .replace(",", "{,}"))


if __name__ == "__main__":
    main()

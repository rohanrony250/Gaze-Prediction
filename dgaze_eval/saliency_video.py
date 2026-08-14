#!/usr/bin/env python3
# saliency_video.py - render the precomputed saliency maps of a session (or ALL 86) as a
# video: the 24x24 saliency HEATMAP evolving over the recording (hotspots = salient regions).
# NOTE: this is the saliency only - the original game footage isn't in the dataset.
#
#   python3 saliency_video.py 0                       # one session -> ./saliency_session00_h300.mp4
#   python3 saliency_video.py --all                   # ALL sessions -> ./saliency_videos_h300/
#   python3 saliency_video.py --all --horizon 600 --maxframes 150 --fps 10 --out my_dir
# options: <session_index>  --all  --horizon 150|300|450|600  --map 0|1  --fps N  --maxframes N  --out DIR

import sys, os
import numpy as np

DATADIR = "/Users/rohanrony/Desktop/TCD/Research/dataset"
SEQSIZE, SALW, SALN = 650, 24, 2
SAL = slice(2 + SEQSIZE, 2 + SEQSIZE + SALW * SALW * SALN)


def opt(args, name, default):
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else default


def render_session(rows, fid, sess, horizon, which, fps, maxframes, outdir, plt, anim, use_ffmpeg):
    idx = np.where(fid == sess)[0]
    if len(idx) == 0:
        print(f"  session {sess:02d}: no rows, skipped"); return
    block = np.array(rows[idx, SAL]).reshape(len(idx), SALN, SALW, SALW)[:, which]
    keep = [0] + [i for i in range(1, len(block)) if not np.array_equal(block[i], block[i - 1])]
    maps = block[keep]
    if maxframes:
        maps = maps[:maxframes]
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(maps[0], cmap="hot", vmin=0, vmax=1, interpolation="bilinear")
    ax.set_xticks([]); ax.set_yticks([])
    ttl = ax.set_title("")

    def upd(i):
        im.set_data(maps[i]); ttl.set_text(f"session {sess}  +{horizon}ms  {i+1}/{len(maps)}")
        return im, ttl

    a = anim.FuncAnimation(fig, upd, frames=len(maps), interval=1000 // fps, blit=False)
    ext = "mp4" if use_ffmpeg else "gif"
    out = os.path.join(outdir, f"saliency_session{sess:02d}_h{horizon}.{ext}")
    a.save(out, writer=(anim.FFMpegWriter(fps=fps) if use_ffmpeg else anim.PillowWriter(fps=fps)))
    plt.close(fig)
    print(f"  session {sess:02d}: {len(idx)} frames -> {len(maps)} maps -> {out}", flush=True)


def main():
    args = sys.argv[1:]
    horizon = int(opt(args, "--horizon", 300))
    fps = int(opt(args, "--fps", 6))
    which = int(opt(args, "--map", 0))
    maxframes = int(opt(args, "--maxframes", 0))
    all_mode = "--all" in args
    outdir = opt(args, "--out", f"saliency_videos_h{horizon}" if all_mode else ".")
    sess = next((int(a) for a in args if a.isdigit()), 0)

    crow = f"{DATADIR}/_cache_DGaze_{horizon}_s4_rows.npy"
    cfid = f"{DATADIR}/_cache_DGaze_{horizon}_s4_fid.npy"
    if not os.path.exists(crow):
        sys.exit(f"cache not found: {crow}\n-> build it first:  python3 saliency_ablation.py {horizon} --check")
    rows = np.load(crow, mmap_mode="r"); fid = np.load(cfid)

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.animation as anim
    except ImportError:
        sys.exit("matplotlib not installed:  pip3 install matplotlib")
    use_ffmpeg = anim.FFMpegWriter.isAvailable()

    os.makedirs(outdir, exist_ok=True)
    sessions = range(int(fid.max()) + 1) if all_mode else [sess]
    if all_mode:
        print(f"rendering {len(sessions)} sessions (+{horizon}ms) -> {os.path.abspath(outdir)}/  "
              f"[{'mp4' if use_ffmpeg else 'gif'}]   (slow; use --maxframes / --fps to speed up)", flush=True)
    for s in sessions:
        render_session(rows, fid, s, horizon, which, fps, maxframes, outdir, plt, anim, use_ffmpeg)
    print("done." + (f"  -> {os.path.abspath(outdir)}/" if all_mode else ""))


if __name__ == "__main__":
    main()

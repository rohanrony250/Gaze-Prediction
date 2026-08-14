#!/usr/bin/env python3
# build_saliency.py
# Stage 1 of the saliency pipeline: turn a session's captured RGB frames into per-frame 24x24
# saliency maps + timestamps. Stage 2 (the saliency-aware model) aligns these to the CSV rows.
#
# Saliency = spectral-residual (Hou & Zhang, CVPR 2007): a real bottom-up method (novelty vs the
# image's own frequency statistics), NOT luminance. Pure numpy + cv2, no weights/downloads. It sits
# behind `model_fn`, so a deep model (e.g. DeepGaze) can drop in later - our ablation showed the
# saliency-model choice barely moves the downstream gaze result, so this is the tested default.
#
#   python3 build_saliency.py <session>_frames            # one session
#   python3 build_saliency.py --all                       # all ~/Desktop/headset_data/*_frames
#   python3 build_saliency.py --all --out DIR --size 24
#
# Output: <out>/saliency_<session>.npz  with  t_ms (K,)  and  maps (K,size,size) in [0,1].

import os, re, sys, glob, time
import numpy as np
import cv2
from PIL import Image

HEADSET = os.path.expanduser("~/Desktop/headset_data")
_TS = re.compile(r"_(\d+)\.jpg$")


def parse_ts(fname):
    """frame_000249_31136.jpg -> 31136.0 (the trailing t_ms stamp)."""
    m = _TS.search(fname)
    if not m:
        raise ValueError(f"no timestamp in {fname}")
    return float(m.group(1))


def list_frames(d):
    """(t_ms, path) for every .jpg in d, sorted by time."""
    return sorted((parse_ts(f), os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".jpg"))


def to_gray(rgb):
    return rgb[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def spectral_saliency(gray, work=64):
    """Spectral-residual bottom-up saliency; returns a work x work float map."""
    g = cv2.resize(gray.astype(np.float32), (work, work), interpolation=cv2.INTER_AREA)
    F = np.fft.fft2(g)
    logA = np.log(np.abs(F) + 1e-8).astype(np.float32)
    R = logA - cv2.blur(logA, (3, 3))                                    # spectral residual
    sal = np.abs(np.fft.ifft2(np.exp(R + 1j * np.angle(F)))) ** 2        # reconstruct + square
    return cv2.GaussianBlur(sal.astype(np.float32), (0, 0), sigmaX=work / 24.0)


def to_grid(sal, size=24):
    """Area-downsample to size x size, min-max normalise to [0,1] (constant map -> zeros)."""
    s = cv2.resize(sal.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    lo, hi = float(s.min()), float(s.max())
    return (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s)


def process_session(frames_dir, model_fn=None, size=24, progress=False, batch=8):
    """Return (t_ms (K,), maps (K,size,size)) for one *_frames folder; frames run through model_fn in batches."""
    model_fn = model_fn or make_model("spectral")
    frames = list_frames(frames_dir)
    ts = np.array([t for t, _ in frames], np.float32)
    maps = np.zeros((len(frames), size, size), np.float32)
    step = max(1, len(frames) // 10); nxt = step; t0 = time.time()
    for i in range(0, len(frames), batch):
        imgs = [np.asarray(Image.open(p).convert("RGB")) for _, p in frames[i:i + batch]]
        for j, sal in enumerate(model_fn(imgs)):           # model_fn: list of imgs -> list of 2D maps
            maps[i + j] = to_grid(sal, size)
        done = min(i + batch, len(frames))
        if progress and (done >= nxt or done == len(frames)):
            print(f"      {done}/{len(frames)}  ({done / max(1e-9, time.time() - t0):.1f} fps)", flush=True)
            nxt += step
    return ts, maps


def make_model(name="spectral"):
    """model_fn(imgs)->list of 2D saliency maps (batched). 'spectral' (no deps) or 'deepgaze' (DeepGaze IIE)."""
    if name == "spectral":
        return lambda imgs: [spectral_saliency(to_gray(im)) for im in imgs]
    if name == "deepgaze":
        import torch, deepgaze_pytorch                              # lazy: only imported when selected
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        net = deepgaze_pytorch.DeepGazeIIE(pretrained=True).float().to(dev).eval()  # .float() -> MPS-safe

        def fn(imgs):                                              # DeepGaze outputs log-densities
            h, w = imgs[0].shape[:2]
            arr = np.stack([im[..., :3].transpose(2, 0, 1) for im in imgs]).astype(np.float32)  # (B,3,H,W)
            it = torch.from_numpy(arr).to(dev)
            cb = torch.zeros((len(imgs), h, w), dtype=torch.float32, device=dev)     # uniform centerbias
            with torch.no_grad():
                out = net(it, cb)[:, 0].float().cpu().numpy()                        # (B,H,W) log-density
            return [np.exp(o) for o in out]                                          # to_grid normalises each
        return fn
    raise ValueError(f"unknown model: {name!r} (use 'spectral' or 'deepgaze')")


def opt(a, k, d):
    return a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else d


def main():
    a = sys.argv[1:]
    size = int(opt(a, "--size", 24))
    name = opt(a, "--model", "spectral")
    bs_ = int(opt(a, "--batch", 8))
    outdir = os.path.expanduser(opt(a, "--out", HEADSET))
    if "--all" in a:
        dirs = sorted(glob.glob(f"{HEADSET}/*_frames"))
    else:
        skip = set()
        for k in ("--out", "--size", "--model", "--batch"):
            if k in a:
                i = a.index(k); skip |= {i, i + 1}
        dirs = [x for j, x in enumerate(a) if j not in skip and not x.startswith("--")]
    dirs = [d for d in dirs if os.path.isdir(d)]
    if not dirs:
        print("usage: build_saliency.py <session>_frames ... | --all  [--model spectral|deepgaze] [--batch N] [--out DIR] [--size N]")
        return
    os.makedirs(outdir, exist_ok=True)
    print(f"loading model '{name}'...", flush=True)
    model_fn = make_model(name)                               # built once, reused across sessions
    for k, d in enumerate(dirs, 1):
        base = os.path.basename(d.rstrip("/")).replace("_frames", "")
        print(f"[{k}/{len(dirs)}] {base}: starting", flush=True)
        ts, maps = process_session(d, model_fn=model_fn, size=size, progress=True, batch=bs_)
        out = os.path.join(outdir, f"saliency_{base}.npz")
        np.savez_compressed(out, t_ms=ts, maps=maps)
        print(f"[{k}/{len(dirs)}] {base}: {len(ts)} frames [{name}] -> {out}", flush=True)


if __name__ == "__main__":
    main()

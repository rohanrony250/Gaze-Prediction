#!/usr/bin/env python3
"""Build every vector figure used by the dissertation, straight from the experiment logs.

    python3 make_figures.py            # -> ../figures/*.pdf (+ the two raster stills)

Nothing here re-trains anything: results are read from dgaze_eval/*.log and the cached
per-frame error arrays in error_dist_lopo.npz.
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import logs  # noqa: E402

EVAL = os.path.abspath(os.path.join(HERE, "..", "..", "dgaze_eval"))
FIG = os.path.abspath(os.path.join(HERE, "..", "figures"))

BLUE, ORANGE, GREY, GREEN, RED = "#1f5fa9", "#e08214", "#8a8a8a", "#2c8c5a", "#b2182b"
HORS = [100, 150, 300]

# Match the dissertation's typeface: tcdthesis loads no font package, so the document is set
# in Computer Modern / Latin Modern. matplotlib bundles cmr10, which is the same design. Each
# figure is drawn at its final printed width so nothing is rescaled -- and no font with it.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,        # cmr10 has no U+2212
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 200,
})

TEXTW = 6.30            # \textwidth in inches: width=\textwidth then means scale 1.0


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("  ->", name)


# ---------------------------------------------------------------- diagrams --
def box(ax, x, y, w, h, text, fc="#eef3fa", ec=BLUE, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.35)


def arrow(ax, p, q, text="", col="#444", rad=0.0, fs=8.5, dy=0.02):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.1,
                                 color=col, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, text, ha="center", va="bottom",
                fontsize=fs, color=col)


def fig_pipeline():
    """The split remote-rendering loop and where the latency is spent."""
    fig, ax = plt.subplots(figsize=(TEXTW, 2.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.02, 0.30, 0.20, 0.40, "Headset\n\nsensors, decode,\ndisplay", "#f5f0e6", ORANGE)
    box(ax, 0.40, 0.30, 0.20, 0.40, "Network\n\nedge or cloud", "#f2f2f2", GREY)
    box(ax, 0.78, 0.30, 0.20, 0.40, "Render server\n\nrender, foveate,\nencode", "#eef3fa", BLUE)
    arrow(ax, (0.22, 0.62), (0.40, 0.62), "head pose + gaze", rad=0.0)
    arrow(ax, (0.60, 0.62), (0.78, 0.62))
    arrow(ax, (0.78, 0.40), (0.60, 0.40), "encoded video", col="#444", dy=-0.075)
    arrow(ax, (0.40, 0.40), (0.22, 0.40))
    ax.annotate("", xy=(0.98, 0.20), xytext=(0.02, 0.20),
                arrowprops=dict(arrowstyle="<->", color=RED, lw=1.1))
    ax.text(0.5, 0.10, r"round-trip latency $L$: the gaze that steered this frame is $L$ old when it is seen",
            ha="center", fontsize=9, color=RED)
    save(fig, "pipeline.pdf")


def fig_acuity():
    """Relative visual acuity against retinal eccentricity (Weymouth-style hyperbolic falloff)."""
    fig, ax = plt.subplots(figsize=(0.62 * TEXTW, 2.6))
    e = np.linspace(0, 40, 400)
    acuity = 1.0 / (1.0 + e / 2.3)          # e2 ~ 2.3 deg: acuity halves at ~2.3 deg eccentricity
    ax.plot(e, acuity, color=BLUE, lw=1.8)
    ax.axvspan(0, 2.5, color=ORANGE, alpha=0.22, lw=0)
    ax.text(3.0, 0.86, "fovea\n($\\leq 2.5^\\circ$)", fontsize=9, color="#a35c00", va="top")
    ax.set_xlabel("eccentricity from the point of gaze (deg)")
    ax.set_ylabel("relative acuity")
    ax.set_xlim(0, 40); ax.set_ylim(0, 1.05)
    save(fig, "acuity.pdf")


def fig_model():
    """The predictor: shared 1-D CNN backbone, residual output head."""
    fig, ax = plt.subplots(figsize=(TEXTW, 2.3))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.00, 0.30, 0.19, 0.46,
        "input window\n$50 \\times 13$\n(0.5 s @ 100 Hz)", "#f5f0e6", ORANGE, 9)
    box(ax, 0.23, 0.30, 0.20, 0.46, "Conv1d $13\\!\\to\\!128$\nBN + ReLU\nMaxPool 2")
    box(ax, 0.47, 0.30, 0.18, 0.46, "FC 128\nFC 128\nFC 2")
    box(ax, 0.69, 0.42, 0.13, 0.22, "$\\widehat{\\Delta g}$", "#e8f3ec", GREEN)
    box(ax, 0.86, 0.42, 0.14, 0.22, "$\\hat g_{t+L}$", "#e8f3ec", GREEN)
    for a, b in ((0.19, 0.23), (0.43, 0.47), (0.65, 0.69), (0.82, 0.86)):
        arrow(ax, (a, 0.53), (b, 0.53))
    ax.text(0.845, 0.30, "$+\\,g_t$", ha="center", fontsize=9, color=GREEN)
    ax.text(0.095, 0.13, "gaze (2), head velocity (2),\n3 nearest objects (9)",
            ha="center", fontsize=8.5, color="#a35c00")
    save(fig, "model.pdf")


def fig_dgaze_arch():
    """DGaze as published: motion-sequence stream + saliency stream."""
    fig, ax = plt.subplots(figsize=(TEXTW, 2.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.00, 0.56, 0.24, 0.30, "head velocity +\n3 nearest objects\n$50\\times11$", "#f5f0e6", ORANGE, 9)
    box(ax, 0.00, 0.12, 0.24, 0.30, "saliency maps\n$24\\times24\\times2$", "#fdeef0", RED, 9)
    box(ax, 0.30, 0.56, 0.22, 0.30, "1-D CNN\nencoder")
    box(ax, 0.30, 0.12, 0.22, 0.30, "FC saliency\nencoder", "#fdeef0", RED)
    box(ax, 0.58, 0.34, 0.16, 0.30, "concat\n+ FC")
    box(ax, 0.80, 0.34, 0.20, 0.30, "gaze at\n$t+L$", "#e8f3ec", GREEN)
    arrow(ax, (0.24, 0.71), (0.30, 0.71))
    arrow(ax, (0.24, 0.27), (0.30, 0.27))
    arrow(ax, (0.52, 0.71), (0.58, 0.56))
    arrow(ax, (0.52, 0.27), (0.58, 0.42))
    arrow(ax, (0.74, 0.49), (0.80, 0.49))
    ax.text(0.41, 0.03, "this work removes the saliency stream (Section 6.5)",
            ha="center", fontsize=8.5, color=RED, style="italic")
    save(fig, "dgaze_arch.pdf")


# ----------------------------------------------------------------- results --
def fig_lopo():
    """Per-participant held-out error, model vs persistence, at every horizon."""
    lopo = logs.parse_lopo(os.path.join(EVAL, "lopo_0624_0836.log"))
    pids = sorted(lopo[300], key=lambda p: lopo[300][p][0])
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 2.8), sharey=False)
    for ax, ms in zip(axes, HORS):
        dg = [lopo[ms][p][0] for p in pids]
        pe = [lopo[ms][p][2] for p in pids]
        x = np.arange(len(pids))
        ax.bar(x - 0.2, pe, 0.4, color=GREY, label="persistence")
        ax.bar(x + 0.2, dg, 0.4, color=BLUE, label="this work")
        ax.set_xticks([]); ax.set_title(f"+{ms} ms")
        ax.set_xlabel("participants (sorted)")
        if ms == 100:
            ax.set_ylabel("mean angular error (deg)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    save(fig, "lopo.pdf")


def fig_errdist():
    """Distribution of the per-frame error: bounded at zero, heavy right tail."""
    z = np.load(os.path.join(EVAL, "error_dist_lopo.npz"))
    fig, ax = plt.subplots(figsize=(TEXTW, 2.8))
    xmax = 30.0
    grid = np.linspace(0, xmax, 400)
    for i, ms in enumerate(HORS):
        e = np.asarray(z[f"{ms}__predicted"], float)
        hist, edges = np.histogram(np.clip(e, 0, xmax), bins=160, range=(0, xmax), density=True)
        dens = np.interp(grid, 0.5 * (edges[1:] + edges[:-1]), hist)
        col = [BLUE, ORANGE, RED][i]
        ax.fill_between(grid, dens, color=col, alpha=0.22, lw=0)
        ax.plot(grid, dens, color=col, lw=1.5,
                label=f"+{ms} ms (median {np.median(e):.2f}$^\\circ$, p95 {np.percentile(e, 95):.1f}$^\\circ$)")
        ax.axvline(np.percentile(e, 95), color=col, ls=":", lw=1.0)
    ax.set_xlim(-0.6, xmax); ax.set_xlabel("per-frame angular error (deg)")
    ax.set_ylabel("probability density"); ax.legend(fontsize=8.5)
    ax.text(0.46, 0.42, "dotted lines: p95,\nthe percentile that sizes\nthe high-quality region",
            transform=ax.transAxes, fontsize=8.5, color="#555")
    save(fig, "errdist.pdf")


def fig_ior():
    """Paired per-participant effect of the IOR features at +100 ms."""
    base = logs.parse_lopo(os.path.join(EVAL, "lopo_0624_0836.log"))
    ior = logs.parse_lopo(os.path.join(EVAL, "abl_ior_lopo_0625_1041.log"))
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.7))
    pids = sorted(base[100])
    for p in pids:
        axes[0].plot([0, 1], [base[100][p][0], ior[100][p][0]], color=BLUE, lw=0.9,
                     marker="o", ms=2.5, alpha=0.75)
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["base", "+ IOR"])
    axes[0].set_xlim(-0.25, 1.25); axes[0].set_ylabel("mean angular error (deg)")
    axes[0].set_title("+100 ms: every participant improves")
    x = np.arange(3)
    d = [100 * (logs.mean_of(base, ms, 0) - logs.mean_of(ior, ms, 0)) / logs.mean_of(base, ms, 0)
         for ms in HORS]
    axes[1].bar(x, d, 0.5, color=[BLUE, BLUE, GREY])
    for xi, di in zip(x, d):
        axes[1].text(xi, di + 0.12, f"{di:.1f}%", ha="center", fontsize=9)
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"+{m} ms" for m in HORS])
    axes[1].set_ylabel("error reduction from IOR (%)"); axes[1].set_ylim(0, 6.5)
    axes[1].set_title("the effect is short-horizon only")
    save(fig, "ior.pdf")


def fig_region():
    """What prediction buys: a smaller high-quality region, hence less bandwidth."""
    reg = logs.parse_region(os.path.join(EVAL, "phase6_lopo_0708_1206.log"))
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.7))
    x = np.arange(3)
    Rp = [reg[ms][95][0] for ms in HORS]
    Rq = [reg[ms][95][1] for ms in HORS]
    Rf = [reg[ms][95][2] for ms in HORS]
    axes[0].bar(x - 0.26, Rf, 0.25, color=GREY, label="fixed (screen centre)")
    axes[0].bar(x, Rq, 0.25, color=ORANGE, label="persistence")
    axes[0].bar(x + 0.26, Rp, 0.25, color=BLUE, label="predicted")
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"+{m} ms" for m in HORS])
    axes[0].set_ylabel("region radius $R$ (deg)")
    axes[0].set_ylim(0, 46)
    axes[0].legend(fontsize=8.5, loc="upper left")
    sav_q = [100 * (1 - (p / q) ** 2) for p, q in zip(Rp, Rq)]
    sav_f = [100 * (1 - (p / f) ** 2) for p, f in zip(Rp, Rf)]
    axes[1].plot(x, sav_f, "o-", color=GREY, label="vs fixed")
    axes[1].plot(x, sav_q, "s-", color=ORANGE, label="vs persistence")
    for xi, a, b in zip(x, sav_f, sav_q):
        axes[1].text(xi, a + 2.0, f"{a:.0f}%", ha="center", fontsize=8.5, color="#555")
        axes[1].text(xi, b + 2.0, f"{b:.0f}%", ha="center", fontsize=8.5, color="#a35c00")
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"+{m} ms" for m in HORS])
    axes[1].set_ylabel("high-quality bandwidth saved (%)")
    axes[1].set_ylim(0, 90); axes[1].legend(fontsize=8.5)
    save(fig, "region.pdf")


AGE_ROW = re.compile(r"^\s+(\d+)\s+[\d,]+\s+[\d.]+\s+[\d.]+\s+(-?[\d.]+)\s+(-?[\d.]+)%")


def parse_freshness(path):
    """-> {horizon_ms: (ages, benefit_pct)} for the ALL-frames block of each horizon."""
    out, ms, inall = {}, None, False
    with open(path) as f:
        for line in f:
            m = re.match(r"^=== horizon \+(\d+) ms ===", line)
            if m:
                ms, inall = int(m.group(1)), False
                continue
            if "-- ALL frames" in line:
                inall = True
                continue
            if line.strip().startswith("--") or line.strip().startswith("->"):
                inall = False
            m = AGE_ROW.match(line)
            if m and inall and ms:
                a, _, pct = int(m.group(1)), float(m.group(2)), float(m.group(3))
                out.setdefault(ms, ([], []))
                out[ms][0].append(a); out[ms][1].append(pct)
    return out


def fig_saliency():
    """Saliency: negligible on both datasets, and what value it has decays with map age."""
    fresh = parse_freshness(os.path.join(EVAL, "temporal_full_0703_1436.log"))
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.7))
    # left: capacity-matched gain vs horizon, both datasets
    auth_h, auth_g = [150, 300, 450, 600], [-1.1, -0.3, +0.4, +0.8]
    ours_h, ours_g = [100, 150, 300, 450, 600], [-0.2, -0.1, -0.3, -0.2, +0.3]
    axes[0].axhline(0, color="#bbb", lw=0.8)
    axes[0].plot(auth_h, auth_g, "o-", color=GREY, label="DGaze data (3 seeds)")
    axes[0].plot(ours_h, ours_g, "s-", color=BLUE, label="our data, LOPO/12")
    axes[0].set_xlabel("prediction horizon (ms)")
    axes[0].set_ylabel("accuracy gain from saliency (%)")
    axes[0].set_ylim(-2.0, 2.0); axes[0].legend(fontsize=8.5)
    axes[0].set_title("adding saliency changes almost nothing")
    # right: benefit decays as the map goes stale
    for ms, col in zip(sorted(fresh), [BLUE, ORANGE, GREEN, RED]):
        a, g = fresh[ms]
        axes[1].plot(a, g, "-o", ms=2.5, color=col, lw=1.2, label=f"+{ms} ms")
    axes[1].axhline(0, color="#bbb", lw=0.8)
    axes[1].set_xlabel("age of the saliency map (ms)")
    axes[1].set_ylabel("saliency benefit (%)")
    axes[1].legend(fontsize=8.5, ncol=2)
    axes[1].set_title("its value is front-loaded")
    save(fig, "saliency.pdf")


def fig_horizon_growth():
    """Error and the margin over persistence, both as functions of the horizon."""
    lopo = logs.parse_lopo(os.path.join(EVAL, "lopo_0624_0836.log"))
    fig, ax = plt.subplots(figsize=(0.60 * TEXTW, 2.7))
    dg = [logs.mean_of(lopo, ms, 0) for ms in HORS]
    li = [logs.mean_of(lopo, ms, 1) for ms in HORS]
    pe = [logs.mean_of(lopo, ms, 2) for ms in HORS]
    ax.plot(HORS, pe, "o--", color=GREY, label="persistence")
    ax.plot(HORS, li, "^--", color=ORANGE, label="ridge linear")
    ax.plot(HORS, dg, "s-", color=BLUE, label="this work")
    ax.set_xlabel("prediction horizon (ms)")
    ax.set_ylabel("mean angular error (deg)")
    ax.set_xticks(HORS); ax.legend(fontsize=8.5, loc="upper left")
    save(fig, "horizon.pdf")


# ------------------------------------------------------- stills from a session --
FRAMES = os.path.expanduser("~/Desktop/headset_data/gaze_data_20250526_142147_P0034_frames")
PALE_HORSE, DARK_HORSE = "frame_000151_19491.jpg", "frame_001722_211673.jpg"
WOLF, DEER = "frame_000804_99789.jpg", "frame_000963_120100.jpg"


def _load(name, size=512, gamma=1.5, folder=None):
    """Upscale a captured 256x256 eye-camera frame; the gamma lift is for print legibility
    only (the scene is dusk-lit) and is applied uniformly, so it cannot flatter a comparison."""
    import cv2
    img = cv2.imread(os.path.join(folder or FRAMES, name))
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LANCZOS4)
    img = cv2.addWeighted(img, 1.5, cv2.GaussianBlur(img, (0, 0), 1.5), -0.5, 0)
    lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], np.uint8)
    return cv2.LUT(img, lut)


def fig_scene():
    """Four eye-camera frames captured in the experimental scene."""
    import cv2
    strip = np.hstack([_load(n, 384) for n in (PALE_HORSE, DARK_HORSE, WOLF, DEER)])
    cv2.imwrite(os.path.join(FIG, "scene.png"), strip)
    print("  -> scene.png")


def fig_foveation():
    """The same frame before and after foveation, with the high-quality region marked."""
    import cv2
    img = _load(DARK_HORSE, 512)
    n = img.shape[0]
    cx, cy = int(0.44 * n), int(0.40 * n)                 # the horse, i.e. where the eyes are
    r_in, r_out = 0.16 * n, 0.34 * n                      # sharp core, then a soft falloff band
    small = cv2.resize(cv2.resize(img, (n // 14, n // 14)), (n, n))
    blur = cv2.GaussianBlur(small, (0, 0), 3)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    t = np.clip((np.hypot(xx - cx, yy - cy) - r_in) / (r_out - r_in), 0, 1)
    mask = (1 - t * t * (3 - 2 * t))[..., None]           # smoothstep: no visible ring
    fov = (img * mask + blur * (1 - mask)).astype(np.uint8)
    for a in range(0, 360, 14):                            # dashed circle at the sharp/blur boundary
        p = np.radians(a); q = np.radians(a + 7)
        cv2.line(fov, (int(cx + r_in * np.cos(p)), int(cy + r_in * np.sin(p))),
                 (int(cx + r_in * np.cos(q)), int(cy + r_in * np.sin(q))), (255, 255, 255), 2, cv2.LINE_AA)
    pair = np.hstack([img, np.full((n, 6, 3), 255, np.uint8), fov])
    for x0, txt in ((8, "full quality"), (n + 14, "foveated")):
        cv2.putText(pair, txt, (x0, n - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(FIG, "foveation.png"), pair)
    print("  -> foveation.png")


def main():
    os.makedirs(FIG, exist_ok=True)
    for fn in (fig_pipeline, fig_acuity, fig_model, fig_dgaze_arch, fig_lopo,
               fig_errdist, fig_ior, fig_region, fig_saliency, fig_horizon_growth,
               fig_scene, fig_foveation):
        print(fn.__name__)
        fn()


if __name__ == "__main__":
    main()

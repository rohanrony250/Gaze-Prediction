#!/usr/bin/env python3
"""Emit the LaTeX bodies of every results table, read directly from the experiment logs.

    python3 make_tables.py        # -> ../chapters/generated/*.tex

Keeping these generated (rather than typed) means a number in the dissertation cannot drift
away from the run that produced it; test_make_tables.py asserts the headline values.
"""
import glob
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import logs  # noqa: E402
import texgen  # noqa: E402

EVAL = os.path.abspath(os.path.join(HERE, "..", "..", "dgaze_eval"))
OUT = os.path.abspath(os.path.join(HERE, "..", "chapters", "generated"))
HORS = [100, 150, 300]

BASE_LOG = os.path.join(EVAL, "lopo_0624_0836.log")
IOR_LOG = os.path.join(EVAL, "abl_ior_lopo_0625_1041.log")
REGION_LOG = os.path.join(EVAL, "phase6_lopo_0708_1206.log")
ERRDIST_LOG = os.path.join(EVAL, "errdist_lopo_0714_1007.log")
AUTHORS_SAL_LOG = os.path.join(EVAL, "saliency_curve_0627_1602.log")
INFER_LOG = os.path.join(EVAL, "infer_0809_1730.log")


def write(name, body):
    texgen.write(name.replace(".tex", ""), body)


def signed(value, decimals=1, pct=True):
    """A signed number set in maths mode, so the minus is a real minus rather than a
    hyphen -- a text hyphen is narrower than "+" and leaves a column of gains ragged."""
    return f"${value:+.{decimals}f}$" + ("\\%" if pct else "")


def col(lopo, ms, i):
    return np.array([t[i] for t in lopo[ms].values()])


def wilcoxon_p(a, b):
    """Two-sided paired Wilcoxon over participants, formatted for a table cell.

    With 16 pairs the smallest attainable two-sided p is 2/2^16 = 3.05e-5, which all
    three model-vs-persistence comparisons hit; the text says so rather than letting
    the number read as an ordinary p-value."""
    from scipy.stats import wilcoxon
    return wilcoxon(a, b).pvalue


def fmt_p(p):
    """A p-value in LaTeX scientific notation."""
    e = math.floor(math.log10(p))
    return f"${p / 10 ** e:.1f}\\times10^{{{e}}}$"


def tbl_lopo():
    """Headline accuracy: macro mean +/- std per predictor, the win count and the
    paired significance test against persistence."""
    lopo = logs.parse_lopo(BASE_LOG)
    rows = []
    for ms in HORS:
        dg, li, pe = (col(lopo, ms, i) for i in (0, 1, 2))
        rows.append(f"{ms} & \\textbf{{{dg.mean():.2f}}} $\\pm$ {dg.std():.2f} & "
                    f"{li.mean():.2f} $\\pm$ {li.std():.2f} & "
                    f"{pe.mean():.2f} $\\pm$ {pe.std():.2f} & "
                    f"{signed(100 * (pe.mean() - dg.mean()) / pe.mean())} & "
                    f"{int((dg < pe).sum())}\\,/\\,{len(dg)} & "
                    f"{fmt_p(wilcoxon_p(dg, pe))} \\\\")
    write("tbl_lopo.tex", "\n".join(rows))
    return lopo


def txt_ridge(lopo):
    """Per-participant win counts and p-values against the ridge baseline, for the
    sentence that would otherwise claim a mean-only victory."""
    parts = []
    for ms in HORS:
        dg, li = col(lopo, ms, 0), col(lopo, ms, 1)
        p = wilcoxon_p(dg, li)
        ptxt = "p<0.0001" if p < 1e-4 else f"p={p:.3f}"
        parts.append(f"{int((dg < li).sum())}\\,/\\,{len(dg)} at {ms}\\,ms (${ptxt}$)")
    write("txt_ridge.tex", ", ".join(parts[:-1]) + " and " + parts[-1])


def txt_inference():
    """What one prediction costs, against the latency budget it is spent inside."""
    inf = logs.parse_inference(INFER_LOG)
    cpu1 = inf["devices"]["cpu"][1]
    gpu = inf["devices"].get("mps") or inf["devices"].get("cuda")
    big = max(gpu)
    body = (f"{inf['params']:,}".replace(",", "{,}") + " parameters ("
            f"{inf['mb']:.2f}\\,MB in single precision), and a single forward pass costs "
            f"{cpu1[0]:.2f}\\,ms on one CPU core ({cpu1[1]:.2f}\\,ms at the 99th percentile); "
            f"batching {big} concurrent users onto the GPU costs {gpu[big][0]:.2f}\\,ms in total, "
            f"or {gpu[big][0] / big:.3f}\\,ms per user")
    write("txt_inference.tex", body)


def tbl_perparticipant(lopo):
    """Appendix: every fold, every horizon."""
    pids = sorted(lopo[300], key=lambda p: lopo[300][p][0])
    rows = []
    for p in pids:
        cells = " & ".join(f"{lopo[ms][p][0]:.2f} & {lopo[ms][p][2]:.2f}" for ms in HORS)
        rows.append(f"\\texttt{{{p}}} & {cells} \\\\")
    write("tbl_perparticipant.tex", "\n".join(rows))


def tbl_errdist():
    """Shape of the per-frame error distribution (micro-averaged over all folds)."""
    hdr = re.compile(r"^\s+(\d+) ms\s+([\d,]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+[\d.]+"
                     r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")
    rows = []
    with open(ERRDIST_LOG) as f:
        for line in f:
            m = hdr.match(line)
            if m:
                ms, n, mean, sd, med, p90, p95, p99, ratio = m.groups()
                rows.append(f"{ms} & {int(n.replace(',', '')):,} & {mean} & {sd} & {med} & "
                            f"{p90} & {p95} & {p99} & {ratio} \\\\".replace(",", "{,}"))
    assert len(rows) == 3, rows
    write("tbl_errdist.tex", "\n".join(rows))


def tbl_ior():
    """Context features: base vs +IOR under LOPO, with the paired Wilcoxon test."""
    from scipy.stats import wilcoxon
    base, ior = logs.parse_lopo(BASE_LOG), logs.parse_lopo(IOR_LOG)
    rows = []
    for ms in HORS:
        pids = sorted(base[ms])
        b = np.array([base[ms][p][0] for p in pids])
        a = np.array([ior[ms][p][0] for p in pids])
        p = wilcoxon(b, a).pvalue
        ptxt = "$<0.0001$" if p < 1e-4 else f"${p:.4f}$"
        rows.append(f"{ms} & {b.mean():.2f} & {a.mean():.2f} & {signed(a.mean() - b.mean(), 2, False)} & "
                    f"{signed(100 * (a.mean() - b.mean()) / b.mean())} & "
                    f"{int((a < b).sum())}\\,/\\,{len(b)} & {ptxt} \\\\")
    write("tbl_ior.tex", "\n".join(rows))


def tbl_saliency():
    """Capacity-matched saliency ablation on both datasets."""
    auth = {}
    hor, cur = re.compile(r"^=== horizon \+(\d+) ms ==="), None
    with open(AUTHORS_SAL_LOG) as f:
        for line in f:
            m = hor.match(line)
            if m:
                cur = int(m.group(1))
            m = re.match(r"\s+with-saliency test = ([\d.]+)", line)
            if m and cur:
                auth.setdefault(cur, {})["with"] = float(m.group(1))
            m = re.match(r"\s+no-saliency\s+test = ([\d.]+)", line)
            if m and cur:
                auth.setdefault(cur, {})["no"] = float(m.group(1))
            m = re.match(r"\s+saliency gain\s+= ([+-][\d.]+)%", line)
            if m and cur:
                auth.setdefault(cur, {})["gain"] = float(m.group(1))
    rows = []
    for ms in sorted(auth):
        a = auth[ms]
        rows.append(f"{ms} & {a['with']:.3f} & {a['no']:.3f} & {signed(a['gain'])} \\\\")
    write("tbl_saliency_authors.tex", "\n".join(rows))


def tbl_saliency_ours():
    """Capacity-matched saliency ablation on our own data, LOPO over 12 participants."""
    pat = re.compile(r"^\s+\+(\d+)ms\s+with ([\d.]+)\+/-([\d.]+)\s+no ([\d.]+)\+/-([\d.]+)\s+"
                     r"gain ([+-][\d.]+)%\s+\(saliency helps in (\d+)/(\d+)\)")
    rows = []
    with open(os.path.join(EVAL, "v4_lopo_0707_1256.log")) as f:
        for line in f:
            m = pat.match(line)
            if m:
                ms, w, ws, n, ns, g, k, tot = m.groups()
                rows.append(f"{ms} & {w} $\\pm$ {ws} & {n} $\\pm$ {ns} & {signed(float(g))} & "
                            f"{k}\\,/\\,{tot} \\\\")
    assert len(rows) == 5, rows
    write("tbl_saliency_ours.tex", "\n".join(rows))


def tbl_signal():
    """Why the object channels fail: correlation of each candidate input with the
    residual the model must predict, and the crossover that matches the ablation."""
    found = sorted(glob.glob(os.path.join(EVAL, "signal_*.log")))
    if not found:
        print("  -- no signal_*.log yet; skipping tbl_signal")
        return
    s = logs.parse_signal(found[-1])
    rows = []
    for ms in HORS:
        gv, off, on, n = s[ms]
        lead = "\\textbf{%s}" % f"{gv:.3f}" if gv > off else f"{gv:.3f}"
        trail = f"{off:.3f}" if gv > off else "\\textbf{%s}" % f"{off:.3f}"
        rows.append(f"{ms} & {lead} & {trail} & {on:.3f} \\\\")
    write("tbl_signal.tex", "\n".join(rows))

    # Where does the ordering reverse? That horizon is the ablation's turning point.
    flip = next((ms for ms in HORS if s[ms][1] > s[ms][0]), None)
    write("txt_signal.tex",
          f"gaze velocity is the stronger predictor at {HORS[0]}\\,ms "
          f"({s[HORS[0]][0]:.2f} against {s[HORS[0]][1]:.2f}) and the weaker one by "
          f"{flip}\\,ms ({s[flip][0]:.2f} against {s[flip][1]:.2f})"
          if flip else "gaze velocity is the stronger predictor at every horizon tested")


def objabl_log():
    """Newest object-geometry ablation log, or None if the sweep has not been run."""
    found = sorted(glob.glob(os.path.join(EVAL, "objabl_*.log")))
    return found[-1] if found else None


def tbl_objabl():
    """Capacity-matched, seed-matched ablation of the object-geometry channels.

    Skipped silently until the sweep has been run, so the document keeps building."""
    path = objabl_log()
    if path is None:
        print("  -- no objabl_*.log yet; skipping tbl_objabl (run the sweep first)")
        return
    a = logs.parse_object_ablation(path)
    rows = []
    for ms in HORS:
        pids = sorted(a[ms])
        w = np.array([a[ms][p][0] for p in pids])
        n = np.array([a[ms][p][1] for p in pids])
        helps = int((w < n).sum())
        p = wilcoxon_p(w, n) if len(pids) > 5 else float("nan")
        ptxt = fmt_p(p) if p == p else "---"
        rows.append(f"{ms} & {w.mean():.2f} & {n.mean():.2f} & "
                    f"{signed(w.mean() - n.mean(), 2, False)} & "
                    f"{signed(100 * (n.mean() - w.mean()) / n.mean())} & "
                    f"{helps}\\,/\\,{len(pids)} & {ptxt} \\\\")
    write("tbl_objabl.tex", "\n".join(rows))

    # Verdict for the prose. Stated in terms of the cost of *including* the channels,
    # because that is the direction the result turned out to run.
    strongest = max(HORS, key=lambda ms: np.mean([a[ms][p][0] - a[ms][p][1]
                                                  for p in a[ms]]))
    pids = sorted(a[strongest])
    w = np.array([a[strongest][p][0] for p in pids])
    n = np.array([a[strongest][p][1] for p in pids])
    cost = 100 * (w.mean() - n.mean()) / n.mean()
    write("txt_objabl.tex",
          f"including them costs {abs(cost):.1f}\\% of accuracy at {strongest}\\,ms "
          f"(\\dg{{{w.mean():.2f}}} against \\dg{{{n.mean():.2f}}} without), and does so for "
          f"{len(pids) - int((w < n).sum())} of {len(pids)} participants")


def matrix_log():
    """Newest jitter matrix log, or None if the sweep has not been run yet."""
    found = sorted(glob.glob(os.path.join(EVAL, "jitter_*.log")))
    return found[-1] if found else None


def tbl_matrix():
    """Horizon mismatch: each trained model scored at each arrival time.

    Persistence is one row rather than nine cells because it depends only on the arrival
    time -- which is also the invariant the sweep asserts. Skipped silently until the
    sweep has been run, so the document keeps building in the meantime."""
    path = matrix_log()
    if path is None:
        print("  -- no jitter_*.log yet; skipping tbl_matrix (run the sweep first)")
        return
    m = logs.parse_matrix(path)

    def cell(tr, ev):
        pids = sorted(m[(tr, ev)])
        dg = np.array([m[(tr, ev)][p][0] for p in pids])
        pe = np.array([m[(tr, ev)][p][1] for p in pids])
        return dg, pe

    # Grouped matched / arrives-late / arrives-early, so the asymmetry between the two
    # mismatch directions is visible as block structure rather than having to be hunted.
    groups = [("Matched", [(h, h) for h in HORS]),
              ("Arrives late (horizon under-estimated)",
               [(tr, ev) for tr in HORS for ev in HORS if ev > tr]),
              ("Arrives early (horizon over-estimated)",
               [(tr, ev) for tr in HORS for ev in HORS if ev < tr])]
    rows = []
    for gi, (label, keys) in enumerate(groups):
        if gi:
            rows.append("\\midrule")
        rows.append(f"\\multicolumn{{7}}{{@{{}}l@{{}}}}{{\\emph{{{label}}}}} \\\\")
        for tr, ev in keys:
            dg, pe = cell(tr, ev)
            wins = int((dg < pe).sum())
            p = wilcoxon_p(dg, pe)
            rel = 100 * (pe.mean() - dg.mean()) / pe.mean()
            bold = "\\textbf{%s}" % f"{dg.mean():.2f}" if wins == 0 else f"{dg.mean():.2f}"
            rows.append(f"\\quad +{tr} & +{ev} & {bold} & {pe.mean():.2f} & "
                        f"{signed(rel)} & {wins}\\,/\\,{len(dg)} & {fmt_p(p)} \\\\")
    write("tbl_matrix.tex", "\n".join(rows))

    # The one combination where prediction is worse than doing nothing, quoted in prose.
    worst = min(((tr, ev) for tr in HORS for ev in HORS if tr != ev),
                key=lambda k: (cell(*k)[1].mean() - cell(*k)[0].mean()))
    dg, pe = cell(*worst)
    write("txt_matrix.tex",
          f"a model trained for +{worst[0]}\\,ms whose frame arrives at +{worst[1]}\\,ms errs by "
          f"\\dg{{{dg.mean():.2f}}} against \\dg{{{pe.mean():.2f}}} for persistence --- "
          f"{abs(100 * (pe.mean() - dg.mean()) / pe.mean()):.0f}\\% \\emph{{worse}} than not "
          f"predicting at all, for {len(dg) - int((dg < pe).sum())} of {len(dg)} participants")


def tbl_region():
    """The payoff: region radius per policy, and bandwidth saved."""
    reg = logs.parse_region(REGION_LOG)
    rows = []
    for ms in HORS:
        for C in (95, 99):
            Rp, Rq, Rf, sq, sf = reg[ms][C]
            lead = f"\\multirow{{2}}{{*}}{{{ms}}}" if C == 95 else ""
            rows.append(f"{lead} & {C}\\% & {Rf:.1f} & {Rq:.1f} & \\textbf{{{Rp:.1f}}} & "
                        f"{signed(sq, 0)} & {signed(sf, 0)} \\\\")
        if ms != HORS[-1]:
            rows.append("\\midrule")
    write("tbl_region.tex", "\n".join(rows))


def sensitivity():
    """How far does the saving vs persistence move if the foveal radius is doubled to 5 deg?

    Computed from the cached full-precision per-frame errors, so it matches the log's own
    percentages rather than a recomputation on rounded radii."""
    z = np.load(os.path.join(EVAL, "error_dist_lopo.npz"))
    out = []
    for ms in HORS:
        p = np.percentile(z[f"{ms}__predicted"], 95)
        q = np.percentile(z[f"{ms}__persistence"], 95)
        base = 100 * (1 - ((p + 3.5) / (q + 3.5)) ** 2)      # phi = 2.5, tau = 1.0
        wide = 100 * (1 - ((p + 6.0) / (q + 6.0)) ** 2)      # phi = 5.0, tau = 1.0
        out.append((ms, base, wide))
    body = ", ".join(f"{ms}\\,ms {b:.0f}\\%~$\\to$~{w:.0f}\\%" for ms, b, w in out)
    write("txt_sensitivity.tex", body)


def main():
    os.makedirs(OUT, exist_ok=True)
    lopo = tbl_lopo()
    txt_ridge(lopo)
    txt_inference()
    tbl_perparticipant(lopo)
    tbl_errdist()
    tbl_ior()
    tbl_saliency()
    tbl_saliency_ours()
    tbl_region()
    tbl_matrix()
    tbl_objabl()
    tbl_signal()
    sensitivity()


if __name__ == "__main__":
    main()

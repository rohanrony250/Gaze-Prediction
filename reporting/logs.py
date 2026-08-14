#!/usr/bin/env python3
"""Parse the experiment logs so every figure/table number is read, never retyped."""
import re

FOLD = re.compile(r"^\[fold\s+\d+/\d+\]\s+test=(\S+)")
ROW = re.compile(r"^\s+\+(\d+)ms:\s+DGaze=([\d.]+)\s+lin=([\d.]+)\s+persist=([\d.]+)")


def parse_lopo(path):
    """-> {horizon_ms: {participant: (dgaze, linear, persistence)}} from a v2/v3 LOPO log."""
    out, pid = {}, None
    with open(path) as f:
        for line in f:
            m = FOLD.match(line)
            if m:
                pid = m.group(1)
                continue
            m = ROW.match(line)
            if m and pid:
                ms = int(m.group(1))
                out.setdefault(ms, {})[pid] = tuple(float(m.group(i)) for i in (2, 3, 4))
    return out


def parse_region(path):
    """-> {horizon_ms: {coverage_pct: (R_pred, R_persist, R_fixed, save_vs_persist, save_vs_fixed)}}.

    The two savings are taken from the log rather than recomputed, because the run had the
    full-precision percentiles and the printed radii are rounded to 0.1 deg."""
    out, ms = {}, None
    hor = re.compile(r"^\+(\d+) ms latency")
    cov = re.compile(r"^\s+(\d+)% coverage:\s+R_pred=\s*([\d.]+)\s+R_persist=\s*([\d.]+)\s+"
                     r"R_fixed=\s*([\d.]+) deg\s+bandwidth vs persist=\s*([+-]?\d+)%\s+"
                     r"vs fixed=\s*([+-]?\d+)%")
    with open(path) as f:
        for line in f:
            m = hor.match(line)
            if m:
                ms = int(m.group(1))
                continue
            m = cov.match(line)
            if m and ms:
                out.setdefault(ms, {})[int(m.group(1))] = tuple(float(m.group(i)) for i in range(2, 7))
    return out


def parse_signal(path):
    """-> {horizon_ms: (gaze_velocity_r, object_offset_r, on_object_r, n_frames)}.

    From predictive_signal.py: how strongly each candidate input correlates with the
    gaze residual the model must predict."""
    out = {}
    row = re.compile(r"^\+(\d+)ms\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d,]+)")
    with open(path) as f:
        for line in f:
            m = row.match(line)
            if m:
                out[int(m.group(1))] = (float(m.group(2)), float(m.group(3)),
                                        float(m.group(4)),
                                        int(m.group(5).replace(",", "")))
    return out


def parse_object_ablation(path):
    """-> {horizon_ms: {participant: (with_obj, no_obj, persistence)}} from an
    --ablate-objects log. Both arms come from one seed-matched sweep, so the pair is
    genuinely matched and a signed-rank test over participants is valid."""
    out, pid = {}, None
    fold = re.compile(r"^\[fold\s+\d+/\d+\]\s+test=(\S+)")
    row = re.compile(r"^\s+\+(\d+)ms:\s+with_obj=([\d.]+)\s+no_obj=([\d.]+)\s+"
                     r"persist=([\d.]+)")
    with open(path) as f:
        for line in f:
            m = fold.match(line)
            if m:
                pid = m.group(1)
                continue
            m = row.match(line)
            if m and pid:
                out.setdefault(int(m.group(1)), {})[pid] = tuple(
                    float(m.group(i)) for i in (2, 3, 4))
    return out


def parse_matrix(path):
    """-> {(train_ms, eval_ms): {participant: (model, persistence)}} from a --horizon-matrix log.

    The diagonal reproduces the headline LOPO result; the off-diagonal is the cost of a
    frame arriving at a different time than the model was trained for."""
    out, pid, tr = {}, None, None
    fold = re.compile(r"^\[fold\s+\d+/\d+\]\s+test=(\S+)")
    trn = re.compile(r"^\s+train=\+(\d+)ms")
    ev = re.compile(r"^\s+eval=\+(\d+)ms:\s+DGaze=([\d.]+)\s+persist=([\d.]+)")
    with open(path) as f:
        for line in f:
            m = fold.match(line)
            if m:
                pid = m.group(1)
                continue
            m = trn.match(line)
            if m:
                tr = int(m.group(1))
                continue
            m = ev.match(line)
            if m and pid and tr:
                key = (tr, int(m.group(1)))
                out.setdefault(key, {})[pid] = (float(m.group(2)), float(m.group(3)))
    return out


def parse_inference(path):
    """-> {'params': int, 'mb': float, devices: {dev: {batch: (mean_ms, p99_ms)}}}.

    From a measure_inference.py log: what one forward pass of the deployed predictor
    costs, which is the reciprocal of the bandwidth saving it buys."""
    out = {"devices": {}}
    dev = None
    par = re.compile(r"^params total\s+:\s+(\d+)")
    size = re.compile(r"^fp32 size MB\s+:\s+([\d.]+)")
    dhdr = re.compile(r"^-- device (\S+) --")
    row = re.compile(r"^\s+batch=(\d+)\s+mean=\s*([\d.]+)ms\s+p99=\s*([\d.]+)ms")
    with open(path) as f:
        for line in f:
            m = par.match(line)
            if m:
                out["params"] = int(m.group(1))
                continue
            m = size.match(line)
            if m:
                out["mb"] = float(m.group(1))
                continue
            m = dhdr.match(line)
            if m:
                dev = m.group(1)
                out["devices"][dev] = {}
                continue
            m = row.match(line)
            if m and dev:
                out["devices"][dev][int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    return out


def mean_of(lopo, ms, col):
    """Mean over participants of column 0=DGaze, 1=linear, 2=persistence."""
    v = [t[col] for t in lopo[ms].values()]
    return sum(v) / len(v)

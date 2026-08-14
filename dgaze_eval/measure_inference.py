#!/usr/bin/env python3
# Inference cost of the deployed predictor.
#
# The dissertation claims a bandwidth saving; the reciprocal question is what the
# predictor costs to run. This measures it: parameter count, model size, and
# forward-pass latency at the batch sizes a server would actually use (one user
# per frame, and batched across concurrent users).
#
# Inference only -- no training, no data. Timing depends on the architecture, not
# on the weights, so no checkpoint is needed.
#
#   python3 measure_inference.py | tee infer_$(date +%m%d_%H%M).log

import os
import sys
import time

import numpy as np
import torch

DGAZE = os.path.expanduser("~/Desktop/TCD/Research/DGaze-master/DGaze")
sys.path.insert(0, DGAZE)
from models.DGazeModels import DGaze_ET_GazeHeadObject  # noqa: E402

SEQ, NF = 50, 13
BATCHES = [1, 8, 32, 128]
WARMUP, ITERS = 20, 200


def bench(model, dev, batch):
    """-> (mean_ms, p99_ms) for one forward pass at this batch size."""
    x = torch.randn(batch, SEQ, NF, device=dev)
    with torch.no_grad():
        for _ in range(WARMUP):
            model(x)
        sync(dev)
        ts = []
        for _ in range(ITERS):
            t0 = time.perf_counter()
            model(x)
            sync(dev)
            ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(ts)), float(np.percentile(ts, 99))


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def main():
    torch.manual_seed(0)
    model = DGaze_ET_GazeHeadObject(SEQ, NF, 2, 0.5).eval()

    n_par = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 ** 2

    print("=" * 72)
    print("Predictor inference cost")
    print("=" * 72)
    print(f"torch {torch.__version__}")
    print(f"params total   : {n_par}")
    print(f"params trainable: {n_tr}")
    print(f"fp32 size MB   : {mb:.2f}")
    print(f"input          : {SEQ} x {NF}")
    print(f"warmup/iters   : {WARMUP}/{ITERS}")

    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))

    for dev in devs:
        m = model.to(dev)
        print(f"\n-- device {dev.type} --")
        for b in BATCHES:
            mean, p99 = bench(m, dev, b)
            per = mean / b
            print(f"  batch={b:<4} mean={mean:7.3f}ms  p99={p99:7.3f}ms  "
                  f"per_sample={per:7.4f}ms")

    print("\ndone")


if __name__ == "__main__":
    main()

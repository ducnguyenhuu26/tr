"""Training-step throughput of one process; ``scripts/campaign.py`` runs several.

Prints ``ready`` after warm-up, waits for a line on stdin so that all processes
start together, then prints steps per second.
"""

from __future__ import annotations

import argparse
import time

import torch

from .experiments import initialize_cuda_device, uniform_wrong_labels
from .models import TheoryResidualMLP
from .objectives import training_losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--depth", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=8.0)
    a = ap.parse_args()
    device = initialize_cuda_device(a.device)
    model = TheoryResidualMLP(a.depth, 128).to(device)
    optim = torch.optim.SGD([b.weight for b in model.blocks], lr=0.01)
    x = torch.randn(128, 3, 32, 32, device=device)
    y = torch.arange(128, device=device) % 10

    def steps(count):
        for _ in range(count):
            good = model.stacked_goodness(x, y, uniform_wrong_labels(y, 10), local=True)
            objective, loss = training_losses(*good, "ranking_ffa", 2.0)
            optim.zero_grad(set_to_none=True)
            objective.backward()
            optim.step()
        return float(loss)  # wait for the device

    steps(10)
    print("ready", flush=True)
    input()
    began, done = time.perf_counter(), 0
    while time.perf_counter() - began < a.seconds:
        steps(10)
        done += 10
    print(done / (time.perf_counter() - began), flush=True)


if __name__ == "__main__":
    main()

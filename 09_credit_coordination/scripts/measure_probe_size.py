"""Utilization of finished checkpoints on probes of different size (no training).

Both probes come from the validation split of the run, so the test split stays closed.

Usage: python scripts/measure_probe_size.py --root CAMPAIGN --data DATA --out probe.csv \
           --stages r3_cifar10_inv r3_cifar10_sqrt
Runs already present in the output are skipped.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).parent)]
from measure_turning import load  # noqa: E402
from credit_coordination.experiments import (  # noqa: E402
    dataset,
    stratified_diagnostic_indices,
    uniform_wrong_labels,
)
from credit_coordination.objectives import training_losses  # noqa: E402

PROBE_SEED = 91_000  # fixed before the runs; unrelated to the training seeds


def utilization(model, x, y, neg):
    """D, Omega and CUE of both rules at one state, with a constant number of backward passes.

    The logged diagnostics visit the blocks one by one, which is quadratic in depth.
    """
    weights = [block.weight for block in model.blocks]

    def gradients(method, local):
        loss, _ = training_losses(*model.stacked_goodness(x, y, neg, local), method, 2.0)
        return [g.double() for g in torch.autograd.grad(loss, weights)]

    task = [len(weights) * b for b in gradients("aggregate_bp", False)]
    rows = {}
    for rule in ("ranking_ffa", "direct_ffa"):
        update = gradients(rule, True)
        descent = float(sum((p * g).sum() for p, g in zip(task, update)))
        budget = float(sum(p.norm() * g.norm() for p, g in zip(task, update)))
        rows[rule] = {"D": descent, "O": budget, "CUE": descent / budget}
    return rows


def measure(model, validation, size, seed, device, classes):
    """Local and shared pair weights on one balanced probe of ``size`` pairs."""
    indices, _ = stratified_diagnostic_indices(
        validation, size // classes, PROBE_SEED + seed, classes
    )
    x = torch.stack([validation[i][0] for i in indices]).to(device)
    y = torch.tensor([int(validation.targets[i]) for i in indices])
    generator = torch.Generator().manual_seed(PROBE_SEED + seed)
    neg = uniform_wrong_labels(y, classes, generator=generator)
    return utilization(model, x, y.to(device), neg.to(device))


def recorded_status(run):
    return json.loads((run / "status.json").read_text(encoding="utf-8")).get("status")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stages", nargs="+", required=True)
    ap.add_argument("--sizes", nargs="+", type=int, default=[100, 1000])
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    done = []
    if a.out.exists():
        with a.out.open(encoding="utf-8") as f:
            done = list(csv.DictReader(f))
    seen, cache, splits = {r["run_id"] for r in done}, {}, {}
    device = torch.device(a.device)
    for stage in a.stages:
        for path in sorted((a.root / stage / "runs").glob("*/checkpoint.pt")):
            run = path.parent
            job = json.loads((run / "config_resolved.json").read_text(encoding="utf-8"))
            if run.name in seen or job["method"] not in ("ranking_ffa", "direct_ffa"):
                continue
            if recorded_status(run) != "ok":
                print(f"skipped, not finished: {run}")
                continue
            model, *_, cfg = load(run, a.data, cache)
            model = model.to(device).eval()
            key = (cfg["dataset"], job["seed"])
            if key not in splits:
                source = {"dataset": key[0], "protocol": "theory_aligned"}
                source["data_root"] = str(a.data / key[0])
                splits[key] = dataset(source, job["seed"])[1]
            classes = model.label.num_embeddings
            for size in a.sizes:
                found = measure(model, splits[key], size, job["seed"], device, classes)
                for rule, row in found.items():
                    meta = {k: job[k] for k in ("method", "depth", "seed")}
                    values = {k: row[k] for k in ("CUE", "D", "O")}
                    base = {"run_id": run.name, "stage": stage, **meta, "size": size}
                    done.append({**base, "rule": rule, **values})
            a.out.parent.mkdir(parents=True, exist_ok=True)
            with a.out.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, list(done[-1]))
                writer.writeheader()
                writer.writerows(done)
            print(stage, job["method"], job["depth"], job["seed"], flush=True)


if __name__ == "__main__":
    main()

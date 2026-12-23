"""Open the official test split once for the final checkpoints of finished stages.

Usage: python scripts/evaluate_test.py --root CAMPAIGN --data DATA --out OUT --confirm-final
A checkpoint that already has a result is never evaluated again.
"""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

STAGES = {"g2": "cifar10", "g6_fashion": "fashion_mnist", "g6_cifar100": "cifar100"}
FIELDS = "stage run_id method depth seed validation_accuracy test_accuracy".split()


def final_validation(run):
    with (run / "training.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("val_acc")]
    return float(max(rows, key=lambda r: int(r["epoch"]))["val_acc"])


def one(task):
    stage, run, data, out, device = task
    from credit_coordination.final_evaluation import evaluate

    path = Path(out) / stage / f"{run.name}.json"
    if not path.exists():
        evaluate(run / "checkpoint.pt", data, path, device, confirm_final=True)
    job = json.loads((run / "config_resolved.json").read_text(encoding="utf-8"))
    test = json.loads(path.read_text(encoding="utf-8"))["accuracy"]
    values = (stage, run.name, job["method"], job["depth"], job["seed"])
    return dict(zip(FIELDS, (*values, final_validation(run), test)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--confirm-final", action="store_true")
    a = ap.parse_args()
    if not a.confirm_final:
        ap.error("the test split is opened once: add --confirm-final")
    tasks = []
    for stage, dataset in STAGES.items():
        runs = sorted((a.root / stage / "runs").glob("*/checkpoint.pt"))
        planned = len(sorted((a.root / stage / "runs").glob("*/status.json")))
        if not runs or len(runs) != planned:
            sys.exit(f"STOP: {stage} has {len(runs)} checkpoints for {planned} runs")
        tasks += [(stage, p.parent, a.data / dataset, a.out, a.device) for p in runs]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        rows = []
        for row in pool.map(one, tasks):
            rows.append(row)
            print(len(rows), "/", len(tasks), *row.values(), flush=True)
    with (a.out / "test_accuracy.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

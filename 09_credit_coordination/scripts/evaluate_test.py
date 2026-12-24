"""Open the official test split once for the final checkpoints behind the reported accuracies.

Usage: python scripts/evaluate_test.py --root CAMPAIGN FOLLOWUP CONFIRM --data DATA \
           --out OUT --confirm-final
Every stage below must be finished in one of the roots. A checkpoint that already has a
result is never evaluated again.
"""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

STAGES = (
    "g2 g4 g4_adam g5_L4 g5_L8 g6_fashion g6_cifar100 "
    "s1_inv s1_sqrt s1_none s2_fashion s2_cifar100 s3_width "
    "r1_fashion_inv r1_fashion_sqrt r1_cifar100_inv r1_cifar100_sqrt r2_width"
).split()
FIELDS = "stage run_id dataset method depth seed validation_accuracy test_accuracy".split()


def final_validation(run):
    with (run / "training.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("val_acc")]
    return float(max(rows, key=lambda r: int(r["epoch"]))["val_acc"])


def one(task):
    stage, run, data, out, device = task
    from credit_coordination.final_evaluation import evaluate

    job = json.loads((run / "config_resolved.json").read_text(encoding="utf-8"))
    path = Path(out) / stage / f"{run.name}.json"
    if not path.exists():
        evaluate(
            run / "checkpoint.pt", data / job["dataset"], path, device, confirm_final=True
        )
    test = json.loads(path.read_text(encoding="utf-8"))["accuracy"]
    depth = job.get("residual_blocks") or job["depth"]  # the CNN names its depth differently
    values = (stage, run.name, job["dataset"], job["method"], depth, job["seed"])
    return dict(zip(FIELDS, (*values, final_validation(run), test)))


def collect(roots, stages):
    """All finished runs, or the reasons why the test split must stay closed."""
    tasks, problems = [], []
    for stage in stages:
        found = [r / stage for r in roots if (r / stage / "runs").is_dir()]
        if len(found) != 1:
            problems.append(f"{stage}: found in {len(found)} roots")
            continue
        runs = sorted((found[0] / "runs").glob("*/checkpoint.pt"))
        states = [
            json.loads(p.read_text(encoding="utf-8")).get("status")
            for p in (found[0] / "runs").glob("*/status.json")
        ]
        if not runs or len(runs) != len(states) or set(states) != {"ok"}:
            problems.append(f"{stage}: {len(runs)} checkpoints, {states.count('ok')} runs ok of {len(states)}")
        tasks += [(stage, p.parent) for p in runs]
    return tasks, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, nargs="+", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--confirm-final", action="store_true")
    a = ap.parse_args()
    tasks, problems = collect(a.root, a.stages)
    if problems:
        sys.exit("STOP, the test split was not opened:\n  " + "\n  ".join(problems))
    print(f"{len(tasks)} finished checkpoints in {len(a.stages)} stages", flush=True)
    if not a.confirm_final:
        ap.error("the test split is opened once: add --confirm-final")
    tasks = [(stage, run, a.data, a.out, a.device) for stage, run in tasks]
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
